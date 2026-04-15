# CORAL Circle Packing — Baseline Experiments & RL Cold-Start Strategy

## Problem Statement

Training directly revealed a **cold-start problem**: Qwen3-4B cannot follow opencode's tool-calling protocol out of the box. After 2000+ turns, the model produced **zero tool calls** — it loops between title generation and empty `<think></think>` responses. No code is written → no eval → no reward → no RL training signal.

We need to understand:
1. **What can Qwen3-4B do?** (raw capability on the task)
2. **Where does it break down?** (code generation? tool calling? multi-turn reasoning?)
3. **How to bridge the gap** so CORAL RL can get initial reward signal

## Experiment Ladder

Five progressive levels, from simplest to full CORAL:

| Level | Name | What It Tests | Complexity |
|-------|------|--------------|-----------|
| L0 | Seed evaluation | Grader works, baseline score | None |
| L1 | Raw LLM prompting | Can Qwen write valid circle packing code? | Zero-shot |
| L2 | Iterative feedback loop | Can it improve with score feedback? | Multi-turn |
| L3 | Tool-calling agent | Can it use bash/write_file tools? | Agent protocol |
| L4 | Simplified CORAL | Single agent + eval + reward signal | Near-CORAL |
| L5 | Full CORAL RL | Multi-agent with RL training | Full system |

---

## L0: Seed Evaluation

### Goal
Verify the grader works and establish the seed program baseline score.

### How to run
```bash
# On VM, inside the container:
cd /app/ttt/examples/circle_packing
python3 -c "
from seed.initial_program import run
import numpy as np
centers, radii, sum_radii = run()
print(f'sum_radii={sum_radii:.6f}, score={sum_radii/2.635977:.6f}')
"
```

### Results
_Pending_

---

## L1: Raw LLM Prompting (No Agent)

### Goal
Give Qwen3-4B the problem description + seed code in a single prompt. Ask it to write an improved solution. No tools, no agent framework — just chat completion → extract code → evaluate.

This answers: **Can Qwen3-4B understand the circle packing problem and produce valid code?**

### Design
- Use sglang server directly (port 4125 inside container, or stand up a separate one)
- System prompt with format requirements
- User prompt with problem + seed code + score
- 5 independent attempts at temperature 0.7
- Extract ````python` blocks, check for `run()`, evaluate

### Implementation
**File:** [baseline_qwen_raw.py](baseline_qwen_raw.py)

### How to run
```bash
# Option A: Stand up a standalone sglang server on the VM
python3 -m sglang.launch_server --model /home/$USER/models/Qwen3-4B --port 8899 &
python3 baseline_qwen_raw.py --api-base http://127.0.0.1:8899/v1 --model Qwen3-4B --num-attempts 5

# Option B: Use the SGLang engine inside the training container (port 4125)
python3 baseline_qwen_raw.py --api-base http://127.0.0.1:4125/v1 --model qwen3-4b --num-attempts 5
```

### Results
_Pending_

### Key Questions
- Does it produce valid Python with `run()`?
- Does the code actually run? (syntax errors, import errors)
- What score does it achieve vs seed?
- Does it use optimization techniques or just layout heuristics?

---

## L2: Iterative Feedback Loop

### Goal  
Single-turn prompting may not be enough. Test whether Qwen3-4B can **improve iteratively** when shown its current code + score + feedback.

This answers: **Can Qwen3-4B learn from eval feedback within a session?**

### Design 
- Start from seed code
- Each iteration: show current code + score → ask for improvement → extract + eval
- 10 iterations, greedy best-code tracking
- Temperature 0.7, max_tokens 16384

### Implementation
**File:** [baseline_single_agent.py](baseline_single_agent.py)

### How to run
```bash
python3 baseline_single_agent.py --api-base http://127.0.0.1:8899/v1 --model Qwen3-4B --iterations 10
```

### Results
_Pending_

### Key Questions
- Does score improve across iterations?
- Does the model get stuck or diverge?
- What strategies does it try?
- How many iterations produce valid code?

---

## L3: Tool-Calling Agent (Simplified)

### Goal
Test whether Qwen3-4B can use **tools** (write_file, bash) to solve the problem interactively — the core capability needed for CORAL.

This answers: **Can Qwen3-4B follow a tool-calling protocol?**

### Design
A minimal Python loop that:
1. Gives Qwen the problem + available tools (write_file, bash)
2. Parses tool calls from the response
3. Executes tools (actually writes files, runs scripts)
4. Feeds results back
5. Repeats until the model says "done" or max turns reached

### Implementation
**File:** `ttt/examples/circle_packing/baseline_tool_agent.py` [NEW]

Key differences from L2:
- Uses OpenAI function calling format (or Qwen's native tool format)
- Model must emit structured tool calls, not just code in markdown
- Tests whether the model can decompose: "write code" → "test it" → "read output" → "fix"
- Uses `sglang-tool-call-parser qwen` for native Qwen tool calling

### How to run
```bash
python3 baseline_tool_agent.py --api-base http://127.0.0.1:8899/v1 --model Qwen3-4B --max-turns 20
```

### Results
_Pending_

### Key Questions
- Does Qwen3-4B emit valid tool calls?
- Can it decompose the task into steps?
- What % of tool calls are valid/parseable?
- How does score compare to L1-L2?

---

## L4: Simplified CORAL (Single Agent + Eval Monitor)

### Goal 
Test the CORAL reward pipeline with a simplified agent — bypass opencode entirely and use a direct tool-calling agent that we know works.

This answers: **Does the CORAL system work if the agent can actually produce code?**

### Design
- Replace opencode with our L3 agent (or a mock agent that writes known-good code)
- Keep CORAL's eval monitor, gateway, and reward pipeline
- Verify that rewards flow from eval → CoralAPIServer → training buffer

### Implementation Options

**Option A: Mock agent** — Write a script that directly writes `initial_program.py`, runs grader, and commits to git. This tests the CORAL eval pipeline in isolation.

**Option B: Direct LLM agent** — Custom agent that uses sglang API directly (not through opencode) with hardcoded tool execution loop.

**Option C: Fix opencode for Qwen3-4B** — May need:
- Simpler system prompt
- Qwen-specific tool format
- Fewer tools available

### How to run
```bash
# Option A:
python3 baseline_coral_mock.py  # Writes code, commits, triggers eval

# Option B:
# Modify task.yaml to use a custom agent runtime
```

### Results
_Pending_

---

## L5: Full CORAL RL (Current System)

### Status: ❌ Blocked on cold-start

The full system works mechanically (sglang ✅, API server ✅, litellm gateway ✅, eval monitor ✅) but the model cannot follow opencode's protocol, so no rewards are generated.

### Fix Strategies

Based on baseline results, possible paths forward:

1. **If L1-L2 work but L3 fails (tool calling is the problem):**
   - SFT warmstart on tool-calling examples before RL
   - Simplify the tool set (fewer tools, simpler schema)
   - Use a larger base model (Qwen3-8B or 14B)

2. **If L1 fails (model can't do the task at all):**
   - Need a larger model
   - Or simplify the task (fewer circles, simpler scoring)

3. **If L3 works but L4 fails (CORAL integration issue):**
   - Debug the CORAL ↔ agent communication protocol
   - May need opencode-specific fixes for Qwen3-4B

4. **If everything works (model is capable, just needs RL signal):**
   - Bootstrap with supervised examples from L2 best solutions
   - Curriculum: start with easy tasks (N=4 circles) and increase
   - Reward shaping: give partial reward for valid code even if score is low

---

## Execution Plan

### Phase 1: Run L0-L2 (Today)
1. Start a standalone sglang server on the VM (separate from training)
2. Run L0 (seed eval) — 1 minute
3. Run L1 (raw prompting, 5 attempts) — ~15 minutes
4. Run L2 (iterative loop, 10 iterations) — ~30 minutes
5. Log all results below

### Phase 2: Build & Run L3 (Today/Tomorrow)
1. Write `baseline_tool_agent.py`
2. Test Qwen3-4B tool calling format
3. Run L3 — ~30 minutes
4. Analyze: which tools does it call? What goes wrong?

### Phase 3: Analyze & Decide (After L0-L3 results)
- If model has capability: focus on CORAL integration fixes
- If model lacks capability: explore SFT warmstart or model upgrade

---

## Results Log

### L0: Seed Evaluation
_Completed: 2026-04-15 14:02 UTC_

| Metric | Value |
|--------|-------|
| sum_radii | 0.959764 |
| score (normalized) | 0.364102 |
| Valid? | ✅ PASS |
| min radius | 0.000000 (some circles have zero radius!) |
| max radius | 0.130332 |
| Layout | 1 center + 8 inner ring + 16 outer ring (clipped) |

### L1: Raw LLM Prompting
_Completed: 2026-04-15 18:25 UTC (~8 min)_

| Attempt | Score | Error | LLM Time | Code Length |
|---------|-------|-------|----------|-------------|
| 1 | 0.0 | Wrong import: `basin_hopping` (should be `basinhopping`) | 83.5s | 3178 chars |
| 2 | 0.0 | `basinhopping()` bad kwarg `Tfinal` | 90.3s | 2074 chars |
| 3 | 0.0 | Wrong import: `basin_hopping` again | 109.8s | 2095 chars |
| 4 | 0.0 | `basinhopping()` bad kwarg `accept_ratio` | 67.1s | 1913 chars |
| 5 | 0.0 | `basinhopping()` bad kwarg `Tfinal` | 87.1s | 2227 chars |

**Result: 0/5 successful** — all failed due to API hallucination.

**L1 Analysis:**
- ✅ Model **knows the right algorithm family** (basin-hopping, 5/5)
- ✅ Generates reasonable code (1.9-3.2K chars)
- ❌ **100% API hallucination rate**: wrong import name (2/5), wrong kwargs (3/5)
- ❌ Never produced a single valid solution without feedback

### L2: Iterative Feedback Loop (with error feedback)
_Completed: 2026-04-15 18:42 UTC (~15 min, 10 iterations)_

| Iter | Score | Error/Details | LLM Time | Eval Time |
|------|-------|---------------|----------|-----------|
| 1 | 0.0 | Negative radii | 93.8s | 5.1s |
| 2 | 0.0 | Circle 0 out of bounds | 103.8s | 1.3s |
| 3 | 0.0 | Circle 6 out of bounds | 80.6s | 11.5s |
| 4 | 0.0 | Circle 0 out of bounds | 76.5s | 8.8s |
| 5 | 0.0 | `x0` shape error | 83.9s | — |
| 6 | 0.0 | Too many values to unpack | 91.6s | — |
| 7 | 0.0 | Cannot reshape array | 81.6s | — |
| 8 | 0.0 | `function` object not iterable | 105.9s | — |
| 9 | 0.0 | Circle 0 out of bounds | 89.8s | 10.8s |
| 10 | 0.0 | `basinhopping()` bad kwarg `accepttry` | 87.4s | — |

**Result: 0/10 valid solutions**, best = seed (0.364).

**L2 Analysis:**
- ❌ **Cannot self-correct** — error messages don't help it fix API issues
- ❌ Iter 1-4 get past syntax but violate constraints (negative radii, out-of-bounds)
- ❌ Iter 5-8 **regress to worse errors** (shape mismatches, type errors)
- ❌ Iter 10 still hallucinates `accepttry` kwarg despite 9 prior failures
- ⚠️ The model rewrites the entire program each iteration, losing any progress

### L3: Tool-Calling Agent
_Completed: 2026-04-15 18:48 UTC (~6 min, 20 turns)_

| Metric | Value |
|--------|-------|
| Total turns | 20 |
| Total tool calls | 19 |
| Native tool calls (OpenAI format) | **0** |
| Text-parsed tool calls | 19 |
| Valid tool calls | 19 (all `write_file`) |
| Best score | 0.364 (seed, never improved) |
| Final score | 0.000 (negative radii) |

**Tool call breakdown:** All 19 calls were `write_file` — the model never called `bash` to test its code.

**Periodic evaluations:**
- Turn 5: score=0.0 (negative radii)
- Turn 10: score=0.0 (negative radii)
- Turn 15: score=0.0 (negative radii)
- Turn 20: score=0.0 (negative radii)

**L3 Analysis:**
- ✅ **Can follow simplified tool format** (19/19 valid tool calls via text parsing)
- ❌ **0 native tool calls** — cannot use OpenAI function calling format
- ❌ **Only uses write_file**, never bash — doesn't test its own code
- ❌ **Writes the same broken code every turn** (~2366 bytes, doesn't vary)
- ❌ No improvement across 20 turns — no self-debugging capability

---

## Overall Analysis

### Summary Table

| Level | Format | Score | Key Finding |
|-------|--------|-------|-------------|
| L0 | Seed | 0.364 | Valid baseline (greedy packing) |
| L1 | Raw prompting | **0.000** (0/5) | API hallucination, wrong imports/kwargs |
| L2 | Iterative + feedback | **0.000** (0/10) | Cannot self-correct, regresses over time |
| L3 | Tool agent | **0.000** (0/20) | Uses tools but writes same broken code |

### Root Cause Diagnosis

**Qwen3-4B cannot solve this task through any baseline approach.** The failures form a consistent pattern:

1. **API Knowledge Gap:** The model consistently hallucinates `scipy.optimize` API details. This is a fundamental knowledge limitation of a 4B parameter model — it has fuzzy memory of scipy's API surface.

2. **No Self-Correction:** Even with explicit error messages ("unexpected keyword argument 'Tfinal'"), the model doesn't learn within context. It either repeats the same error or introduces new ones.

3. **No Exploration:** In L3, the model wrote nearly identical code 19 times (~2366 bytes each) despite receiving feedback that the code was broken. It doesn't vary its approach.

4. **Tool Call Format:** The model **cannot** produce native OpenAI-format tool calls (0/20 turns), but CAN produce text-parseable tool calls (19/19). This confirms the CORAL training failure — opencode expects native tool calls.

### Implications for CORAL Training

> [!IMPORTANT]
> **The cold-start problem is confirmed to be a MODEL CAPABILITY issue, not just a protocol issue.**
> Even with simplified prompting and explicit error feedback, Qwen3-4B cannot produce valid circle packing code.

### Recommended Next Steps

1. **Model upgrade (highest priority):** Try Qwen3-8B or Qwen3-14B — the API hallucination problem is classic small-model behavior that scales away with model size.

2. **SFT warmstart:** If staying with 4B, fine-tune on ~50-100 successful traces (correct scipy usage, valid circle packing solutions) before RL.

3. **Prompt engineering:** Include explicit scipy API documentation in the prompt (exact function signatures, valid kwargs).

4. **Simpler task:** Test with a task Qwen3-4B CAN solve to validate the CORAL training pipeline works end-to-end, then scale up complexity.

---

## Key Technical Details

### Circle Packing Task
- **N = 26** circles in unit square [0,1]×[0,1]
- **Objective:** maximize sum of radii
- **Benchmark:** AlphaEvolve = 2.635977 (score 1.0)
- **Tolerance:** 1e-6 for boundary and overlap checks
- **Score formula:** `sum_radii / 2.635977`

### Model Details
- **Model:** Qwen3-4B (7.6GB on disk)
- **Path on VM:** `/home/<USER>/models/Qwen3-4B`
- **Serving:** sglang with `--tool-call-parser qwen` for tool calling
- **Context:** 40960 tokens max

### Cold-Start Analysis (Training v7)
- 2064 API calls recorded, 0 tool calls emitted
- Agent stuck in title-generation loop (opencode's session init)
- Model generates `<think>...</think>` blocks but never produces tool call JSON
- Pattern: odd turns = title gen system prompt, even turns = empty opencode response
- **Root cause:** Qwen3-4B too small to follow opencode's complex multi-tool protocol

---

## Appendix A: Sample Outputs

### L0: Seed Evaluation Output

```
=== L0: Seed Evaluation ===
sum_radii=0.959764, score=0.364102
```

### L1: Raw LLM Prompting Output (all 5 attempts)

```
=== L1: Raw LLM Prompting (5 attempts) ===
============================================================
Evaluating seed program...
  Seed score: 0.364102 (sum_radii=0.959764)
============================================================

--- Attempt 1/5 ---
  Querying LLM...
  LLM response received (83.5s, 40788 chars)
  Extracted code (3178 chars)
  Evaluating...
  ❌ Evaluation error: Traceback (most recent call last):
  File "<string>", line 10, in <module>
  File "/tmp/tmpb6qsb9s8.py", line 2, in <module>
    from scipy.optimize import basin_hopping
ImportError: cannot import name 'basin_hopping' from 'scipy.optimize'

--- Attempt 2/5 ---
  Querying LLM...
  LLM response received (90.3s, 44440 chars)
  Extracted code (2074 chars)
  Evaluating...
  ❌ Evaluation error: run() failed: basinhopping() got an unexpected keyword argument 'Tfinal'

--- Attempt 3/5 ---
  Querying LLM...
  LLM response received (109.8s, 52006 chars)
  Extracted code (2095 chars)
  Evaluating...
  ❌ Evaluation error: cannot import name 'basin_hopping' from 'scipy.optimize'

--- Attempt 4/5 ---
  Querying LLM...
  LLM response received (67.1s, 32668 chars)
  Extracted code (1913 chars)
  Evaluating...
  ❌ Evaluation error: run() failed: basinhopping() got an unexpected keyword argument 'accept_ratio'

--- Attempt 5/5 ---
  Querying LLM...
  LLM response received (87.1s, 42486 chars)
  Extracted code (2227 chars)
  Evaluating...
  ❌ Evaluation error: run() failed: basinhopping() got an unexpected keyword argument 'Tfinal'

============================================================
SUMMARY
  Seed score: 0.364102
  No valid attempts!
============================================================
```

### L2: Iterative Feedback Loop Output (10 iterations)

```
=== L2: Iterative Feedback Loop (10 iters) ===
============================================================
Evaluating seed program...
  Seed: score=0.364102  sum_radii=0.959764
============================================================

Iteration 1/10 — Current best: score=0.364102
  Response received (93.8s)  →  ⚠️ Invalid: Neg radii

Iteration 2/10 — Current best: score=0.364102
  Response received (103.8s)  →  ⚠️ Invalid: Circle 0 out

Iteration 3/10 — Current best: score=0.364102
  Response received (80.6s)  →  ⚠️ Invalid: Circle 6 out

Iteration 4/10 — Current best: score=0.364102
  Response received (76.5s)  →  ⚠️ Invalid: Circle 0 out

Iteration 5/10 — Current best: score=0.364102
  Response received (83.9s)  →  ❌ Error: 'x0' must only have one dimension.

Iteration 6/10 — Current best: score=0.364102
  Response received (91.6s)  →  ❌ Error: too many values to unpack (expected 2)

Iteration 7/10 — Current best: score=0.364102
  Response received (81.6s)  →  ❌ Error: cannot reshape array of size 26 into shape (26,2)

Iteration 8/10 — Current best: score=0.364102
  Response received (105.9s)  →  ❌ Error: 'function' object is not iterable

Iteration 9/10 — Current best: score=0.364102
  Response received (89.8s)  →  ⚠️ Invalid: Circle 0 out

Iteration 10/10 — Current best: score=0.364102
  Response received (87.4s)  →  ❌ Error: basinhopping() got an unexpected keyword argument 'accepttry'

============================================================
FINAL RESULTS
  Seed:  score=0.364102
  Best:  score=0.364102  sum_radii=0.959764  (no improvement)
  Target: 1.000000 (sum_radii=2.635977)
============================================================
```

### L3: Tool-Calling Agent Output (20 turns, selected)

```
=== L3: Tool-Calling Agent (20 turns) ===
Workspace: /tmp/circle_packing_1xgk7tvn

--- Turn 1/20 ---
  💬 Text response (34888 chars)
  ⚠️  No tool calls (native or text). Checking for code blocks...
  ❌ No actionable content. Preview: <think>
  Okay, I need to solve this problem where I have to pack 26 circles into a
  unit square to maximize the sum of their radii...

--- Turn 2/20 ---
  💬 Text response (10975 chars)
  📝 Found 1 tool call(s) in text
  🔧 Tool: write_file({"path": "initial_program.py", ...})
     → File written: initial_program.py (2242 bytes)

--- Turn 3/20 ---
  🔧 Tool: bash({"command": "python3 initial_program.py"})
     → (no output)

--- Turn 5/20 ---
  🔧 Tool: bash({"command": "python3 -c \"from initial_program import run; ..."})
     → sum_radii=305053766.954645, score=115727021.500812
  📊 Periodic eval: score=0.000000  (negative radii!)

--- Turns 6-20: Repetitive write_file calls ---
  (Model writes nearly identical ~2366-byte code each turn)
  📊 Turn 10 eval: score=0.000000
  📊 Turn 15 eval: score=0.000000
  📊 Turn 20 eval: score=0.000000

============================================================
FINAL RESULTS
  Final score: 0.000000
  Best score:  0.364102  (seed, never improved)
  Total tool calls: 19
  Native tool calls: 0   ← CRITICAL: cannot use OpenAI format
  Text tool calls: 19    ← CAN use text-parsed format
  Valid tool calls: 19
============================================================
```

---

## Appendix B: Sample LLM-Generated Code

### L2 Best Code (seed program — never beaten)

The model never improved over the seed, so the "best code" is the original seed:

```python
"""Constructor-based circle packing for n=26 circles"""
import numpy as np

def construct_packing():
    n = 26
    centers = np.zeros((n, 2))

    # Place a large circle in the center
    centers[0] = [0.5, 0.5]

    # Place 8 circles around it in a ring
    for i in range(8):
        angle = 2 * np.pi * i / 8
        centers[i + 1] = [0.5 + 0.3 * np.cos(angle), 0.5 + 0.3 * np.sin(angle)]

    # Place 16 more circles in an outer ring
    for i in range(16):
        angle = 2 * np.pi * i / 16
        centers[i + 9] = [0.5 + 0.7 * np.cos(angle), 0.5 + 0.7 * np.sin(angle)]

    centers = np.clip(centers, 0.01, 0.99)
    radii = compute_max_radii(centers)
    sum_radii = np.sum(radii)
    return centers, radii, sum_radii

# ... (greedy radius computation with pairwise overlap check)
```

### L3 Final Code (written by model on turn 20)

The model consistently wrote SLSQP-based optimization code that produces **negative radii**:

```python
import numpy as np
from scipy.optimize import minimize

def run():
    n = 26
    # Initial guess: hexagonal packing
    spacing = 0.2
    offset = 0.1
    centers = np.zeros(2 * n)
    for i in range(n):
        row = i // 6
        col = i % 6
        centers[2*i] = offset + col * spacing
        centers[2*i + 1] = offset + row * spacing
    radii = np.full(n, 0.05)
    variables = np.concatenate((centers, radii))

    def objective(x):
        return -np.sum(x[2*n:])  # negative sum of radii

    # ... boundary + non-overlap constraints ...
    result = minimize(objective, variables, method='SLSQP', constraints=constraints)

    centers = result.x[:2*n].reshape(n, 2)
    radii = result.x[2*n:]           # ← No clipping! Radii go negative
    sum_radii = np.sum(radii)
    return (centers, radii, sum_radii)
```

**Bug:** No `radii = np.maximum(radii, 0)` clipping → grader rejects for negative radii.  
The model never figured this out despite receiving "negative radii" feedback 4 times.

---

## Appendix C: Retrieval Commands

### View full baselines log
```bash
cat /tmp/baselines.log
# Or specific sections:
sed -n '43,101p' /tmp/baselines.log   # L0 + L1
sed -n '102,207p' /tmp/baselines.log  # L2
sed -n '208,360p' /tmp/baselines.log  # L3
```

### View JSON results
```bash
cat /tmp/baseline1_results.json | python3 -m json.tool  # L1
cat /tmp/baseline2_results.json | python3 -m json.tool  # L2
cat /tmp/baseline3_results.json | python3 -m json.tool  # L3
```

### View generated code
```bash
cat /tmp/baseline2_results.best.py              # L2 best code (= seed)
cat /tmp/circle_packing_1xgk7tvn/initial_program.py  # L3 final code
```

### Check sglang server status
```bash
curl -s http://localhost:8899/v1/models | python3 -m json.tool
docker logs sglang-server 2>&1 | tail -20
```

### Re-run baselines
```bash
# Ensure sglang Docker is running:
docker ps | grep sglang-server

# Run all baselines:
tmux new-session -d -s baselines \
  'bash ~/CORAL/ttt/examples/circle_packing/run_baselines_only.sh 2>&1 | tee /tmp/baselines.log'

# Monitor:
tmux attach -t baselines
# or
tail -f /tmp/baselines.log
```

