#!/bin/bash
# Fallback: Use Docker to serve sglang, run baselines on the host.
# This avoids installing sglang natively on the VM.

set -e

echo "=== Starting sglang via Docker ==="
docker rm -f sglang-server 2>/dev/null || true

# Run sglang inside Docker, expose port 8899
docker run -d \
  --name sglang-server \
  --gpus '"device=0"' \
  --shm-size 16g \
  -v /home/yuchenzz_google_com/models:/models \
  -p 8899:8899 \
  coral-ttt:latest \
  python3 -m sglang.launch_server \
    --model-path /models/Qwen3-4B \
    --host 0.0.0.0 \
    --port 8899 \
    --tp 1 \
    --trust-remote-code

echo "Waiting for sglang to load..."
for i in $(seq 1 60); do
  if curl -s http://localhost:8899/v1/models 2>/dev/null | grep -q data; then
    echo "Server ready after ${i}x5s!"
    curl -s http://localhost:8899/v1/models
    echo ""
    break
  fi
  sleep 5
  echo "  Waiting... (${i}x5s)"
done

echo "sglang serving on http://localhost:8899"
echo ""

# Now run baselines on the host
cd /home/yuchenzz_google_com/CORAL/ttt/examples/circle_packing
API_BASE="http://127.0.0.1:8899/v1"
MODEL="Qwen3-4B"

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
