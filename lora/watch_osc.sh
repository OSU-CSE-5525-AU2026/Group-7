#!/bin/zsh
# Stop the local Mac LoRA run once the OSC run has finished.
# Polls origin/finetuning-prototype every 10 minutes for lora/results/osc/DONE
# (pushed by the OSC job only after all four experiments are benchmarked).
# Exits on its own if the local run finishes first.
#
# Start: nohup lora/watch_osc.sh > lora/adapters/watch_osc.log 2>&1 &
cd "${0:A:h}/.."
export GIT_TERMINAL_PROMPT=0
BRANCH=finetuning-prototype

while true; do
  if ! pgrep -f "lora/run_experiments.sh" >/dev/null; then
    echo "$(date) local run no longer running; nothing to stop. Exiting."
    exit 0
  fi
  if git fetch -q origin "$BRANCH" 2>/dev/null &&
     git cat-file -e "origin/$BRANCH:lora/results/osc/DONE" 2>/dev/null; then
    echo "$(date) OSC DONE found:"
    git show "origin/$BRANCH:lora/results/osc/DONE"
    pkill -TERM -f "lora/run_experiments.sh"   # first, so it starts no benchmark
    pkill -TERM -f "mlx_lm lora -c lora/config.yaml"
    pkill -TERM -f "lora/benchmark.py"
    pkill -TERM -f "caffeinate -i lora/run_experiments.sh"
    sleep 10
    pgrep -fl "run_experiments|mlx_lm lora|lora/benchmark.py" || echo "$(date) local run stopped."
    exit 0
  fi
  sleep 600
done
