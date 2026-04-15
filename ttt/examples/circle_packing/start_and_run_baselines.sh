#!/bin/bash
# Start sglang server and run all baselines.
# This script is designed to run inside tmux on the VM.
set -e

echo "=== Starting sglang server ==="
pkill -f sglang 2>/dev/null || true
sleep 2

python3 -m sglang.launch_server \
  --model-path /home/yuchenzz_google_com/models/Qwen3-4B \
  --host 0.0.0.0 \
  --port 8899 \
  --tp 1 \
  --trust-remote-code &

SGLANG_PID=$!
echo "sglang PID: $SGLANG_PID"

# Wait for server to be ready
echo "Waiting for sglang to load model..."
for i in $(seq 1 60); do
  if curl -s http://localhost:8899/v1/models 2>/dev/null | grep -q data; then
    echo "Server ready after ${i}x5s!"
    break
  fi
  if ! kill -0 $SGLANG_PID 2>/dev/null; then
    echo "ERROR: sglang died!"
    cat /tmp/sglang_err.log 2>/dev/null
    exit 1
  fi
  sleep 5
done

curl -s http://localhost:8899/v1/models
echo ""

# Now run baselines
cd /home/yuchenzz_google_com/CORAL/ttt/examples/circle_packing
API_BASE="http://127.0.0.1:8899/v1"
MODEL="Qwen3-4B"

echo ""
echo "============================================================"
echo "BASELINE EXPERIMENTS — $(date -u)"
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

# L2
echo ""
echo "=== L2: Iterative Feedback Loop (10 iters) ==="
python3 baseline_single_agent.py \
  --api-base "$API_BASE" --model "$MODEL" \
  --iterations 10 --output /tmp/baseline2_results.json

# L3
echo ""
echo "=== L3: Tool-Calling Agent (20 turns) ==="
python3 baseline_tool_agent.py \
  --api-base "$API_BASE" --model "$MODEL" \
  --max-turns 20 --output /tmp/baseline3_results.json

echo ""
echo "============================================================"
echo "ALL BASELINES DONE — $(date -u)"
echo "Results in /tmp/baseline{1,2,3}_results.json"
echo "============================================================"

# Keep sglang running for manual experiments
echo "sglang still running on port 8899. Ctrl-C to stop."
wait $SGLANG_PID
