#!/usr/bin/env python3
"""Baseline 3: Tool-calling agent for circle packing.

Tests whether Qwen3-4B can use tools (write_file, bash, read_file)
to solve the circle packing problem interactively.

This is the key capability needed for CORAL — if the model can't use tools,
CORAL's opencode agent will never produce eval results.

Usage:
    python3 baseline_tool_agent.py --api-base http://127.0.0.1:30000/v1 --model qwen3-4b --max-turns 20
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

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write content to a file. Use this to create or update the solution program.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path to write to (e.g. 'initial_program.py')",
                    },
                    "content": {
                        "type": "string",
                        "description": "The complete file content to write",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command and return stdout/stderr. Use this to run and test your program.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The bash command to execute",
                    },
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "File path to read",
                    },
                },
                "required": ["path"],
            },
        },
    },
]

SYSTEM_PROMPT = """You are a Python optimization expert. Your task is to create a program that packs 26 circles into a unit square to maximize the sum of radii.

You have these tools:
- write_file: Write code to a file
- bash: Run shell commands (to test your code)
- read_file: Read a file

WORKFLOW:
1. Write your solution to `initial_program.py`
2. Test it: `python3 test_format.py` (checks format)
3. Evaluate: `python3 -c "from initial_program import run; c,r,s = run(); print(f'sum_radii={s:.6f}, score={s/2.635977:.6f}')"` 
4. Iterate: read output, fix issues, improve score

REQUIREMENTS for initial_program.py:
- Must define `run()` returning (centers, radii, sum_radii)
- centers: numpy array (26, 2) with (x,y) in [0,1]
- radii: numpy array (26,) with positive values
- No overlaps: dist(i,j) >= r_i + r_j
- All inside square: x-r >= 0, x+r <= 1, y-r >= 0, y+r <= 1
- Only numpy and scipy available
- Must finish within 600 seconds

Target: sum_radii = 2.635977 (best known). Higher is better.

Start by reading the current initial_program.py, then improve it."""


def execute_tool(name: str, arguments: dict, workdir: str) -> str:
    """Execute a tool call and return the result."""
    if name == "write_file":
        path = arguments.get("path", "")
        content = arguments.get("content", "")
        # Security: restrict to workdir
        full_path = os.path.join(workdir, os.path.basename(path))
        with open(full_path, "w") as f:
            f.write(content)
        return f"File written: {os.path.basename(path)} ({len(content)} bytes)"

    elif name == "bash":
        command = arguments.get("command", "")
        try:
            result = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=120,
                cwd=workdir,
            )
            output = ""
            if result.stdout:
                output += result.stdout[:2000]
            if result.stderr:
                output += "\nSTDERR:\n" + result.stderr[:1000]
            if result.returncode != 0:
                output += f"\n(exit code: {result.returncode})"
            return output.strip() or "(no output)"
        except subprocess.TimeoutExpired:
            return "ERROR: Command timed out (120s limit)"
        except Exception as e:
            return f"ERROR: {e}"

    elif name == "read_file":
        path = arguments.get("path", "")
        full_path = os.path.join(workdir, os.path.basename(path))
        if not os.path.exists(full_path):
            return f"ERROR: File not found: {os.path.basename(path)}"
        try:
            content = Path(full_path).read_text()
            if len(content) > 3000:
                content = content[:3000] + "\n... (truncated)"
            return content
        except Exception as e:
            return f"ERROR: {e}"

    return f"ERROR: Unknown tool: {name}"


def query_llm(messages: list, api_base: str, model: str, use_tools: bool = True) -> dict:
    """Send a chat completion request with tools."""
    import httpx

    body = {
        "model": model,
        "messages": messages,
        "max_tokens": 8192,
        "temperature": 0.6,
    }
    if use_tools:
        body["tools"] = TOOLS
        body["tool_choice"] = "auto"

    resp = httpx.post(
        f"{api_base}/chat/completions",
        json=body,
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()


def extract_tool_calls_from_text(text: str) -> list[dict]:
    """Fallback: extract tool calls from text when model doesn't use native format.
    
    Some models emit tool calls as text like:
    <tool_call>{"name": "write_file", "arguments": {...}}</tool_call>
    or as JSON blocks in markdown.
    """
    calls = []
    
    # Try <tool_call> format
    pattern = r'<tool_call>\s*({.*?})\s*</tool_call>'
    for match in re.finditer(pattern, text, re.DOTALL):
        try:
            data = json.loads(match.group(1))
            if "name" in data and "arguments" in data:
                calls.append(data)
        except json.JSONDecodeError:
            pass
    
    # Try ```json blocks with function calls
    if not calls:
        json_blocks = re.findall(r'```(?:json)?\s*({.*?})\s*```', text, re.DOTALL)
        for block in json_blocks:
            try:
                data = json.loads(block)
                if "name" in data and "arguments" in data:
                    calls.append(data)
            except json.JSONDecodeError:
                pass
    
    return calls


def evaluate_final(workdir: str) -> dict:
    """Run final evaluation on initial_program.py in workdir."""
    prog = os.path.join(workdir, "initial_program.py")
    if not os.path.exists(prog):
        return {"error": "No initial_program.py found"}
    
    eval_cmd = f"""python3 -c "
import json, sys, os, time, numpy as np
sys.path.insert(0, '{workdir}')
try:
    from initial_program import run
    start = time.time()
    centers, radii, sum_radii = run()
    et = time.time() - start
    centers = np.array(centers, float); radii = np.array(radii, float)
    if centers.shape != (26, 2) or radii.shape != (26,):
        print(json.dumps({{'error': 'bad shape'}})); sys.exit(0)
    if np.any(radii < 0):
        print(json.dumps({{'error': 'negative radii'}})); sys.exit(0)
    for i in range(26):
        x, y = centers[i]; r = radii[i]
        if x-r < -1e-6 or y-r < -1e-6 or x+r > 1+1e-6 or y+r > 1+1e-6:
            print(json.dumps({{'error': f'circle {{i}} outside'}})); sys.exit(0)
    for i in range(26):
        for j in range(i+1, 26):
            d = np.sqrt(np.sum((centers[i]-centers[j])**2))
            if d < radii[i]+radii[j]-1e-6:
                print(json.dumps({{'error': f'overlap {{i}}-{{j}}'}})); sys.exit(0)
    s = float(np.sum(radii))
    print(json.dumps({{'score': s/2.635977, 'sum_radii': s, 'eval_time': et}}))
except Exception as e:
    print(json.dumps({{'error': str(e)}}))
"
"""
    try:
        result = subprocess.run(
            eval_cmd, shell=True, capture_output=True, text=True, timeout=620
        )
        for line in reversed(result.stdout.strip().split("\n")):
            if line.startswith("{"):
                return json.loads(line)
        return {"error": f"No JSON output. stderr: {result.stderr[:300]}"}
    except Exception as e:
        return {"error": str(e)}


def main():
    parser = argparse.ArgumentParser(description="Baseline 3: Tool-calling agent")
    parser.add_argument("--api-base", default="http://127.0.0.1:30000/v1")
    parser.add_argument("--model", default="qwen3-4b")
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--output", default="baseline3_results.json")
    args = parser.parse_args()

    # Setup workspace
    workdir = tempfile.mkdtemp(prefix="circle_packing_")
    seed_dir = Path(__file__).parent / "seed"
    
    # Copy seed files
    for f in ["initial_program.py", "test_format.py"]:
        src = seed_dir / f
        if src.exists():
            (Path(workdir) / f).write_text(src.read_text())

    print(f"Workspace: {workdir}")
    print(f"Model: {args.model}")
    print(f"Max turns: {args.max_turns}")
    print("=" * 60)

    # Evaluate seed
    seed_result = evaluate_final(workdir)
    seed_score = seed_result.get("score", 0.0)
    print(f"Seed score: {seed_score:.6f}")
    print("=" * 60)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Begin. The workspace has initial_program.py and test_format.py. Start by reading the current code, then improve it."},
    ]

    results = {
        "seed": seed_result,
        "turns": [],
        "tool_calls_total": 0,
        "tool_calls_valid": 0,
        "native_tool_calls": 0,
        "text_tool_calls": 0,
        "best_score": seed_score,
    }

    for turn in range(1, args.max_turns + 1):
        print(f"\n--- Turn {turn}/{args.max_turns} ---")
        t0 = time.time()

        try:
            response = query_llm(messages, args.api_base, args.model)
        except Exception as e:
            print(f"  LLM error: {e}")
            results["turns"].append({"turn": turn, "error": str(e)})
            break

        llm_time = time.time() - t0
        choice = response["choices"][0]
        msg = choice["message"]
        finish_reason = choice.get("finish_reason", "")

        content = msg.get("content", "") or ""
        tool_calls = msg.get("tool_calls", None)

        turn_data = {
            "turn": turn,
            "llm_time": llm_time,
            "finish_reason": finish_reason,
            "content_length": len(content),
            "native_tool_calls": len(tool_calls) if tool_calls else 0,
        }

        # Handle native tool calls
        if tool_calls:
            results["native_tool_calls"] += len(tool_calls)
            messages.append(msg)  # Add assistant message with tool calls

            for tc in tool_calls:
                fn = tc["function"]
                name = fn["name"]
                try:
                    arguments = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                except json.JSONDecodeError:
                    arguments = {}

                results["tool_calls_total"] += 1
                print(f"  🔧 Tool: {name}({json.dumps(arguments)[:100]}...)")

                tool_result = execute_tool(name, arguments, workdir)
                print(f"     → {tool_result[:200]}")
                results["tool_calls_valid"] += 1

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": tool_result,
                })

                turn_data.setdefault("tools", []).append({
                    "name": name,
                    "result_preview": tool_result[:200],
                })

        # Handle text-only response (model didn't use native tool calling)
        elif content:
            print(f"  💬 Text response ({len(content)} chars)")
            
            # Try to extract tool calls from text
            text_calls = extract_tool_calls_from_text(content)
            if text_calls:
                results["text_tool_calls"] += len(text_calls)
                print(f"  📝 Found {len(text_calls)} tool call(s) in text")
                
                messages.append({"role": "assistant", "content": content})
                
                tool_results = []
                for tc in text_calls:
                    name = tc["name"]
                    arguments = tc.get("arguments", {})
                    results["tool_calls_total"] += 1
                    
                    print(f"  🔧 Tool: {name}({json.dumps(arguments)[:100]}...)")
                    tool_result = execute_tool(name, arguments, workdir)
                    print(f"     → {tool_result[:200]}")
                    results["tool_calls_valid"] += 1
                    tool_results.append(f"[{name}]: {tool_result}")

                messages.append({
                    "role": "user",
                    "content": "Tool results:\n" + "\n".join(tool_results),
                })
            else:
                # Pure text — maybe model generated code in markdown?
                print(f"  ⚠️  No tool calls (native or text). Checking for code blocks...")
                code_blocks = re.findall(r'```python\n(.*?)```', content, re.DOTALL)
                if code_blocks:
                    # Take the longest block (likely the full program)
                    code = max(code_blocks, key=len)
                    if "def run" in code or "def construct" in code:
                        print(f"  💡 Found code block ({len(code)} chars), writing to initial_program.py")
                        with open(os.path.join(workdir, "initial_program.py"), "w") as f:
                            f.write(code)
                        messages.append({"role": "assistant", "content": content})
                        
                        # Evaluate
                        eval_result = evaluate_final(workdir)
                        score = eval_result.get("score", 0.0)
                        print(f"  📊 Score: {score:.6f}")
                        if score > results["best_score"]:
                            results["best_score"] = score
                            print(f"  ✅ NEW BEST!")
                        
                        messages.append({
                            "role": "user",
                            "content": f"I saved your code to initial_program.py and evaluated it. Score: {score:.6f} (sum_radii={eval_result.get('sum_radii', 0):.6f}). Target is 1.0. Please continue improving.",
                        })
                        turn_data["eval_score"] = score
                    else:
                        messages.append({"role": "assistant", "content": content})
                        messages.append({
                            "role": "user",
                            "content": "Please use the tools (write_file, bash, read_file) to write and test your solution. Start by reading initial_program.py.",
                        })
                else:
                    print(f"  ❌ No actionable content. Preview: {content[:200]}")
                    messages.append({"role": "assistant", "content": content})
                    messages.append({
                        "role": "user",
                        "content": "Please use the write_file tool to create initial_program.py with your solution, then use bash to test it.",
                    })
        else:
            print(f"  ❌ Empty response (finish_reason={finish_reason})")
            messages.append({"role": "assistant", "content": "(empty)"})
            messages.append({
                "role": "user",
                "content": "Your response was empty. Please write a circle packing solution using the available tools.",
            })
            turn_data["empty"] = True

        # Periodic evaluation
        if turn % 5 == 0 or turn == args.max_turns:
            eval_result = evaluate_final(workdir)
            score = eval_result.get("score", 0.0)
            print(f"\n  📊 Periodic eval: score={score:.6f}")
            if score > results["best_score"]:
                results["best_score"] = score
            turn_data["periodic_eval"] = eval_result

        results["turns"].append(turn_data)

        if finish_reason == "stop" and not tool_calls and not content:
            print("  Model stopped with no output, ending.")
            break

    # Final evaluation
    print(f"\n{'='*60}")
    print("FINAL RESULTS")
    final = evaluate_final(workdir)
    print(f"  Final score: {final.get('score', 0):.6f}")
    print(f"  Best score:  {results['best_score']:.6f}")
    print(f"  Seed score:  {seed_score:.6f}")
    print(f"  Total tool calls: {results['tool_calls_total']}")
    print(f"  Native tool calls: {results['native_tool_calls']}")
    print(f"  Text tool calls: {results['text_tool_calls']}")
    print(f"  Valid tool calls: {results['tool_calls_valid']}")
    print(f"  Workspace: {workdir}")
    print(f"{'='*60}")

    results["final"] = final

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
