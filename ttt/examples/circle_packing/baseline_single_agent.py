#!/usr/bin/env python3
"""Baseline 2: Simplified single-agent loop for circle packing.

No CORAL framework — just a direct LLM-edit-eval loop:
1. Show the LLM the current code + score
2. Ask it to improve
3. Extract code, write to file, grade
4. Repeat

Usage (on the VM with sglang running):
    python3 baseline_single_agent.py --api-base http://127.0.0.1:30000/v1 --model qwen3-4b --iterations 10
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

N = 26
BENCHMARK = 2.635977

SYSTEM_PROMPT = """You are an expert optimizer. You iteratively improve a Python program that packs 26 circles into a unit square to maximize the sum of radii.

RULES:
1. Return ONLY a complete Python file with a `run()` function
2. `run()` must return (centers, radii, sum_radii) where:
   - centers: numpy array shape (26, 2)
   - radii: numpy array shape (26,)
   - sum_radii: float
3. Only numpy and scipy are available
4. Must complete within 600 seconds
5. All circles must be inside the unit square [0,1]×[0,1]
6. No circles may overlap

STRATEGIES that work well:
- L-BFGS-B with differentiable penalty formulation
- Simulated annealing with adaptive cooling
- Basin-hopping with local refinement
- Multi-start optimization from random configurations
- Perturbation + local optimization (shake & polish)

Output your COMPLETE code inside a ```python ... ``` block.
"""


def evaluate_code(code: str, timeout: int = 600) -> dict:
    """Run circle packing code and return evaluation result."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, dir="/tmp") as f:
        f.write(code)
        f.flush()
        prog = f.name

    script = f"""
import json, sys, os, time, numpy as np
N = {N}; BENCHMARK = {BENCHMARK!r}
sys.path.insert(0, os.path.dirname({prog!r}))
mod = __import__({os.path.splitext(os.path.basename(prog))[0]!r})
start = time.time()
try:
    centers, radii, sum_radii = mod.run()
except Exception as e:
    print(json.dumps({{"error": f"run() failed: {{e}}"}})); sys.exit(0)
et = time.time() - start
centers = np.array(centers, float); radii = np.array(radii, float)
if np.isnan(centers).any() or np.isnan(radii).any():
    print(json.dumps({{"score": 0.0, "details": "NaN", "eval_time": et}})); sys.exit(0)
if centers.shape != (N, 2):
    print(json.dumps({{"score": 0.0, "details": f"Bad shape {{centers.shape}}", "eval_time": et}})); sys.exit(0)
if radii.shape != (N,):
    print(json.dumps({{"score": 0.0, "details": f"Bad shape {{radii.shape}}", "eval_time": et}})); sys.exit(0)
if np.any(radii < 0):
    print(json.dumps({{"score": 0.0, "details": "Neg radii", "eval_time": et}})); sys.exit(0)
for i in range(N):
    x, y = centers[i]; r = radii[i]
    if x-r < -1e-6 or y-r < -1e-6 or x+r > 1+1e-6 or y+r > 1+1e-6:
        print(json.dumps({{"score": 0.0, "details": f"Circle {{i}} out", "eval_time": et}})); sys.exit(0)
for i in range(N):
    for j in range(i+1, N):
        d = np.sqrt(np.sum((centers[i]-centers[j])**2))
        if d < radii[i]+radii[j]-1e-6:
            print(json.dumps({{"score": 0.0, "details": f"Overlap {{i}}-{{j}}", "eval_time": et}})); sys.exit(0)
s = float(np.sum(radii))
print(json.dumps({{"score": s/BENCHMARK, "sum_radii": s, "eval_time": et}}))
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, timeout=timeout,
        )
        os.unlink(prog)
        if result.returncode != 0:
            return {"error": result.stderr.strip()[-500:]}
        if not result.stdout.strip():
            return {"error": f"No output. stderr: {result.stderr.strip()[-300:]}"}
        for line in reversed(result.stdout.strip().split("\n")):
            if line.startswith("{"):
                return json.loads(line)
        return {"error": "No JSON in output"}
    except subprocess.TimeoutExpired:
        os.unlink(prog)
        return {"error": "Timeout"}
    except Exception as e:
        os.unlink(prog)
        return {"error": str(e)}


def extract_code(response: str) -> str | None:
    """Extract Python code from LLM response."""
    matches = re.findall(r"```python\n(.*?)```", response, re.DOTALL)
    if matches:
        return max(matches, key=len)
    matches = re.findall(r"```\n(.*?)```", response, re.DOTALL)
    if matches:
        return max(matches, key=len)
    return None


def query_llm(messages: list[dict], api_base: str, model: str) -> str:
    """Send chat completion request."""
    import httpx
    resp = httpx.post(
        f"{api_base}/chat/completions",
        json={
            "model": model,
            "messages": messages,
            "max_tokens": 16384,
            "temperature": 0.7,
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def main():
    parser = argparse.ArgumentParser(description="Baseline 2: Single-agent iterative loop")
    parser.add_argument("--api-base", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default="qwen3-4b")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--output", default="baseline2_results.json")
    args = parser.parse_args()

    # Load seed
    seed_path = Path(__file__).parent / "seed" / "initial_program.py"
    current_code = seed_path.read_text()

    # Evaluate seed
    print("=" * 60)
    print("Evaluating seed program...")
    seed_result = evaluate_code(current_code)
    current_score = seed_result.get("score", 0.0)
    current_sum = seed_result.get("sum_radii", 0.0)
    best_score = current_score
    best_sum = current_sum
    best_code = current_code
    print(f"  Seed: score={current_score:.6f}  sum_radii={current_sum:.6f}")
    print("=" * 60)

    results = {
        "seed": seed_result,
        "iterations": [],
        "best_score": best_score,
        "best_sum_radii": best_sum,
    }

    for iteration in range(1, args.iterations + 1):
        print(f"\n{'='*60}")
        print(f"Iteration {iteration}/{args.iterations}")
        print(f"  Current best: score={best_score:.6f}  sum_radii={best_sum:.6f}")
        print(f"{'='*60}")

        # Build prompt with current best code and score history
        user_msg = f"""Current program (score={current_score:.6f}, sum_radii={current_sum:.6f}):

```python
{current_code}
```

Best score so far: {best_score:.6f} (sum_radii={best_sum:.6f})
Target: 2.635977 (score=1.0)

Improve this program to get a HIGHER sum of radii. Focus on:
- Better initial placement strategy
- More effective optimization algorithm
- Tighter constraint handling
- Higher precision in the solution

Return the COMPLETE improved program with a `run()` function."""

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        print("  Querying LLM...")
        t0 = time.time()
        try:
            response = query_llm(messages, args.api_base, args.model)
        except Exception as e:
            print(f"  ❌ LLM error: {e}")
            results["iterations"].append({"iteration": iteration, "error": str(e)})
            continue
        llm_time = time.time() - t0
        print(f"  Response received ({llm_time:.1f}s)")

        # Extract code
        code = extract_code(response)
        if code is None:
            print("  ❌ No code extracted")
            results["iterations"].append({
                "iteration": iteration,
                "error": "No code extracted",
            })
            continue

        if "def run()" not in code and "def run (" not in code:
            print("  ⚠️  No run() found, appending wrapper")
            # Try common function names
            if "def construct_packing" in code:
                code += "\n\ndef run():\n    return construct_packing()\n"
            elif "def optimize" in code:
                code += "\n\ndef run():\n    return optimize()\n"
            else:
                code += "\n\ndef run():\n    import numpy as np\n    return np.zeros((26,2)), np.zeros(26), 0.0\n"

        # Evaluate
        print("  Evaluating...")
        result = evaluate_code(code)
        score = result.get("score", 0.0)
        sum_radii = result.get("sum_radii", 0.0)
        error = result.get("error", "")
        details = result.get("details", "")
        eval_time = result.get("eval_time", 0.0)

        if error:
            print(f"  ❌ Error: {error}")
        elif details:
            print(f"  ⚠️  Invalid: {details}")
        else:
            delta = score - best_score
            status = "✅ NEW BEST!" if score > best_score else ("→ same" if score == best_score else "↓ worse")
            print(f"  Score: {score:.6f}  sum_radii={sum_radii:.6f}  Δ={delta:+.6f}  {status}  ({eval_time:.1f}s)")

            if score > best_score:
                best_score = score
                best_sum = sum_radii
                best_code = code
                current_code = code
                current_score = score
                current_sum = sum_radii
            elif score > current_score:
                # Not best overall but better than current — use it
                current_code = code
                current_score = score
                current_sum = sum_radii

        results["iterations"].append({
            "iteration": iteration,
            "score": score,
            "sum_radii": sum_radii,
            "error": error,
            "details": details,
            "llm_time": llm_time,
            "eval_time": eval_time,
        })

    # Final summary
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    print(f"  Seed:  score={results['seed'].get('score', 0):.6f}")
    print(f"  Best:  score={best_score:.6f}  sum_radii={best_sum:.6f}")
    valid = [i for i in results["iterations"] if i.get("score", 0) > 0]
    if valid:
        scores = [i["score"] for i in valid]
        print(f"  Mean valid: {sum(scores)/len(scores):.6f}")
        print(f"  Valid iterations: {len(valid)}/{args.iterations}")
    print(f"  Target: 1.000000 (sum_radii=2.635977)")
    print(f"{'='*60}")

    results["best_score"] = best_score
    results["best_sum_radii"] = best_sum

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output}")

    # Save best code
    best_path = Path(args.output).with_suffix(".best.py")
    best_path.write_text(best_code)
    print(f"Best code saved to {best_path}")


if __name__ == "__main__":
    main()
