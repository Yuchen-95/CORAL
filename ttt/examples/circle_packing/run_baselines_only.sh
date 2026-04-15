#!/bin/bash
# Run baselines against already-running sglang server.
# Assumes sglang is serving on http://localhost:8899
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

API_BASE="http://127.0.0.1:8899/v1"
MODEL="Qwen3-4B"

# Verify server is up
echo "Checking sglang server..."
if ! curl -s "$API_BASE/models" | grep -q data; then
  echo "ERROR: sglang not responding on $API_BASE"
  exit 1
fi
echo "Server is up!"
curl -s "$API_BASE/models" | python3 -m json.tool 2>/dev/null || true

echo ""
echo "============================================================"
echo "BASELINE EXPERIMENTS — $(date -u)"
echo "API: $API_BASE  Model: $MODEL"
echo "============================================================"

# L0
echo ""
echo "=== L0: Seed Evaluation ==="
python3 -c "
from seed.initial_program import run
import numpy as np
c, r, s = run()
print(f'sum_radii={s:.6f}, score={s/2.635977:.6f}')
"

# L1
echo ""
echo "=== L1: Raw LLM Prompting (5 attempts) ==="
python3 baseline_qwen_raw.py \
  --api-base "$API_BASE" --model "$MODEL" \
  --num-attempts 5 --output /tmp/baseline1_results.json
echo "=== L1 COMPLETE ==="

# L2
echo ""
echo "=== L2: Iterative Feedback Loop (10 iters) ==="
python3 baseline_single_agent.py \
  --api-base "$API_BASE" --model "$MODEL" \
  --iterations 10 --output /tmp/baseline2_results.json
echo "=== L2 COMPLETE ==="

# L3
echo ""
echo "=== L3: Tool-Calling Agent (20 turns) ==="
python3 baseline_tool_agent.py \
  --api-base "$API_BASE" --model "$MODEL" \
  --max-turns 20 --output /tmp/baseline3_results.json
echo "=== L3 COMPLETE ==="

echo ""
echo "============================================================"
echo "ALL BASELINES DONE — $(date -u)"
echo "Results in /tmp/baseline{1,2,3}_results.json"
echo "============================================================"
