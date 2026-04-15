#!/bin/bash
# Run all baselines sequentially on the VM.
# Usage: tmux new-session -d -s baselines 'bash run_baselines.sh 2>&1 | tee /tmp/baselines.log'
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

API_BASE="http://127.0.0.1:8899/v1"
MODEL="Qwen3-4B"

echo "============================================================"
echo "BASELINE EXPERIMENTS — $(date -u)"
echo "API: $API_BASE  Model: $MODEL"
echo "============================================================"

# L0: Seed evaluation
echo ""
echo "=== L0: Seed Evaluation ==="
python3 -c "
from seed.initial_program import run
import numpy as np
c, r, s = run()
print(f'sum_radii={s:.6f}, score={s/2.635977:.6f}, shape={c.shape}')
"

# L1: Raw LLM prompting (5 attempts)
echo ""
echo "=== L1: Raw LLM Prompting (5 attempts) ==="
python3 baseline_qwen_raw.py \
  --api-base "$API_BASE" \
  --model "$MODEL" \
  --num-attempts 5 \
  --output /tmp/baseline1_results.json

echo ""
echo "=== L1 COMPLETE ==="
echo ""

# L2: Iterative feedback loop (10 iterations)
echo ""
echo "=== L2: Iterative Feedback Loop (10 iterations) ==="
python3 baseline_single_agent.py \
  --api-base "$API_BASE" \
  --model "$MODEL" \
  --iterations 10 \
  --output /tmp/baseline2_results.json

echo ""
echo "=== L2 COMPLETE ==="
echo ""

# L3: Tool-calling agent (20 turns)
echo ""
echo "=== L3: Tool-Calling Agent (20 turns) ==="
python3 baseline_tool_agent.py \
  --api-base "$API_BASE" \
  --model "$MODEL" \
  --max-turns 20 \
  --output /tmp/baseline3_results.json

echo ""
echo "=== L3 COMPLETE ==="
echo ""

echo "============================================================"
echo "ALL BASELINES DONE — $(date -u)"
echo "Results:"
echo "  L1: /tmp/baseline1_results.json"
echo "  L2: /tmp/baseline2_results.json"
echo "  L3: /tmp/baseline3_results.json"
echo "  Full log: /tmp/baselines.log"
echo "============================================================"
