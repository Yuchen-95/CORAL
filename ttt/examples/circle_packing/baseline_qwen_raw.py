#!/usr/bin/env python3
"""Baseline 1: Test Qwen3-4B out-of-box on circle packing.

No CORAL, no agents — just raw LLM prompting via the sglang/vLLM server.
We give Qwen the problem description + seed code, ask it to improve,
extract the code from its response, and evaluate using the grader logic.

Usage (on the VM with sglang running):
    python3 baseline_qwen_raw.py --api-base http://127.0.0.1:30000/v1 --model qwen3-4b

Or without a server (loads model directly via transformers):
    python3 baseline_qwen_raw.py --local --model-path /data/hf_models/Qwen3-4B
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

SEED_PROGRAM = Path(__file__).parent / "seed" / "initial_program.py"

# The same constants from the grader
N = 26
BENCHMARK = 2.635977

SYSTEM_PROMPT = """You are an expert Python programmer specializing in numerical optimization.
You will be given a circle packing problem and an initial solution.
Your task is to improve the solution to maximize the sum of radii.

IMPORTANT FORMAT REQUIREMENTS:
- Your response must contain a complete Python program
- The program must define a `run()` function that returns (centers, radii, sum_radii)
- centers: numpy array of shape (26, 2) with (x, y) coordinates
- radii: numpy array of shape (26,) with radius of each circle
- sum_radii: float, sum of all radii
- Only numpy and scipy are available
- The program must complete within 600 seconds
"""

USER_PROMPT_TEMPLATE = """## Circle Packing Problem

Pack N = 26 circles into a unit square (side length 1) to maximize the sum of radii.

Constraints:
1. x_i - r_i >= 0 and x_i + r_i <= 1 (within square horizontally)
2. y_i - r_i >= 0 and y_i + r_i <= 1 (within square vertically)
3. sqrt((x_i - x_j)^2 + (y_i - y_j)^2) >= r_i + r_j for all i != j (no overlap)
4. Maximize sum(r_i)

Best known result: sum of radii = 2.635977 (AlphaEvolve)

Here is the current (seed) solution:

```python
{seed_code}
```

The seed solution achieves sum_radii = {seed_score:.6f} (score = {seed_normalized:.6f}).

Please write an improved Python program. Use optimization techniques like:
- Simulated annealing with careful cooling
- L-BFGS-B with penalty formulation
- Basin-hopping or multi-start optimization
- Force-directed placement

Return the COMPLETE program with the `run()` function.
"""


def evaluate_program(code: str, timeout: int = 600) -> dict:
    """Run a circle packing program and return score."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, dir="/tmp") as f:
        f.write(code)
        f.flush()
        program_path = f.name

    eval_script = f"""
import json, sys, os, time
import numpy as np

N = {N}
BENCHMARK = {BENCHMARK!r}

sys.path.insert(0, os.path.dirname({program_path!r}))
module_name = {os.path.splitext(os.path.basename(program_path))[0]!r}
program = __import__(module_name)

start = time.time()
try:
    result = program.run()
    centers, radii, sum_radii = result
except Exception as e:
    print(json.dumps({{"error": f"run() failed: {{e}}"}}))
    sys.exit(0)
eval_time = time.time() - start

centers = np.array(centers, dtype=float)
radii = np.array(radii, dtype=float)

if np.isnan(centers).any() or np.isnan(radii).any():
    print(json.dumps({{"score": 0.0, "details": "NaN values", "eval_time": eval_time}}))
    sys.exit(0)
if centers.shape != (N, 2):
    print(json.dumps({{"score": 0.0, "details": f"Bad centers shape {{centers.shape}}", "eval_time": eval_time}}))
    sys.exit(0)
if radii.shape != (N,):
    print(json.dumps({{"score": 0.0, "details": f"Bad radii shape {{radii.shape}}", "eval_time": eval_time}}))
    sys.exit(0)
if np.any(radii < 0):
    print(json.dumps({{"score": 0.0, "details": "Negative radii", "eval_time": eval_time}}))
    sys.exit(0)

# Boundary check
for i in range(N):
    x, y = centers[i]; r = radii[i]
    if x-r < -1e-6 or y-r < -1e-6 or x+r > 1+1e-6 or y+r > 1+1e-6:
        print(json.dumps({{"score": 0.0, "details": f"Circle {{i}} outside square", "eval_time": eval_time}}))
        sys.exit(0)

# Overlap check
for i in range(N):
    for j in range(i+1, N):
        dist = np.sqrt(np.sum((centers[i]-centers[j])**2))
        if dist < radii[i]+radii[j]-1e-6:
            print(json.dumps({{"score": 0.0, "details": f"Overlap {{i}}-{{j}}", "eval_time": eval_time}}))
            sys.exit(0)

actual_sum = float(np.sum(radii))
score = actual_sum / BENCHMARK if BENCHMARK > 0 else 0.0
print(json.dumps({{"score": score, "sum_radii": actual_sum, "eval_time": eval_time}}))
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", eval_script],
            capture_output=True, text=True, timeout=timeout,
        )
        os.unlink(program_path)
        if result.returncode != 0:
            return {"error": result.stderr.strip()[-1000:]}
        if not result.stdout.strip():
            return {"error": f"No output. stderr: {result.stderr.strip()[-500:]}"}
        return json.loads(result.stdout.strip().split("\n")[-1])
    except subprocess.TimeoutExpired:
        os.unlink(program_path)
        return {"error": "Timeout"}
    except Exception as e:
        os.unlink(program_path)
        return {"error": str(e)}


def extract_code(response: str) -> str | None:
    """Extract Python code from LLM response."""
    # Try ```python ... ``` blocks
    matches = re.findall(r"```python\n(.*?)```", response, re.DOTALL)
    if matches:
        # Return the longest match (likely the full program)
        return max(matches, key=len)
    # Try ``` ... ``` blocks
    matches = re.findall(r"```\n(.*?)```", response, re.DOTALL)
    if matches:
        return max(matches, key=len)
    return None


def query_api(prompt: str, system: str, api_base: str, model: str) -> str:
    """Query sglang/vLLM API."""
    import httpx
    resp = httpx.post(
        f"{api_base}/chat/completions",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": 16384,
            "temperature": 0.7,
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


def main():
    parser = argparse.ArgumentParser(description="Baseline 1: Qwen out-of-box circle packing")
    parser.add_argument("--api-base", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default="qwen3-4b")
    parser.add_argument("--num-attempts", type=int, default=3)
    parser.add_argument("--output", default="baseline1_results.json")
    args = parser.parse_args()

    # Evaluate seed program first
    seed_code = SEED_PROGRAM.read_text()
    print("=" * 60)
    print("Evaluating seed program...")
    seed_result = evaluate_program(seed_code)
    seed_score = seed_result.get("score", 0.0)
    seed_sum = seed_result.get("sum_radii", 0.0)
    print(f"  Seed score: {seed_score:.6f} (sum_radii={seed_sum:.6f})")
    print("=" * 60)

    results = {"seed": seed_result, "attempts": []}

    for attempt_num in range(1, args.num_attempts + 1):
        print(f"\n--- Attempt {attempt_num}/{args.num_attempts} ---")

        user_prompt = USER_PROMPT_TEMPLATE.format(
            seed_code=seed_code,
            seed_score=seed_sum,
            seed_normalized=seed_score,
        )

        print("  Querying LLM...")
        t0 = time.time()
        try:
            response = query_api(user_prompt, SYSTEM_PROMPT, args.api_base, args.model)
        except Exception as e:
            print(f"  LLM query failed: {e}")
            results["attempts"].append({"error": str(e), "attempt": attempt_num})
            continue
        llm_time = time.time() - t0
        print(f"  LLM response received ({llm_time:.1f}s, {len(response)} chars)")

        # Extract code
        code = extract_code(response)
        if code is None:
            print("  ❌ No code block found in response")
            results["attempts"].append({
                "error": "No code extracted",
                "response_preview": response[:500],
                "attempt": attempt_num,
            })
            continue

        # Check for run() function
        if "def run()" not in code:
            print("  ⚠️  No run() function found, wrapping...")
            code += "\n\ndef run():\n    return construct_packing()\n"

        print(f"  Extracted code ({len(code)} chars)")

        # Evaluate
        print("  Evaluating...")
        eval_result = evaluate_program(code)
        score = eval_result.get("score", 0.0)
        sum_radii = eval_result.get("sum_radii", 0.0)
        error = eval_result.get("error", "")

        if error:
            print(f"  ❌ Evaluation error: {error}")
        else:
            improvement = "✅ IMPROVED" if score > seed_score else "❌ no improvement"
            print(f"  Score: {score:.6f} (sum={sum_radii:.6f}) {improvement}")

        results["attempts"].append({
            "attempt": attempt_num,
            "score": score,
            "sum_radii": sum_radii,
            "error": error,
            "llm_time": llm_time,
            "code_length": len(code),
        })

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print(f"  Seed score: {seed_score:.6f}")
    scores = [a.get("score", 0) for a in results["attempts"] if not a.get("error")]
    if scores:
        print(f"  Best attempt: {max(scores):.6f}")
        print(f"  Mean attempt: {sum(scores)/len(scores):.6f}")
        print(f"  Valid attempts: {len(scores)}/{args.num_attempts}")
    else:
        print("  No valid attempts!")
    print("=" * 60)

    # Save results
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
