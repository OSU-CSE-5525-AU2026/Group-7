#!/bin/zsh
# Train three epochs, then benchmark each epoch checkpoint (experiments 2-4).
# Experiment 1 (base model) is run separately: lora/benchmark.py --name exp1_base
# Run detached:  nohup caffeinate -i lora/run_experiments.sh > lora/adapters/run.log 2>&1 &
set -e
cd "$(dirname "$0")/.."
PY=.venv-mlx/bin/python
mkdir -p lora/adapters
echo "train start $(date)"
$PY -m mlx_lm lora -c lora/config.yaml > lora/adapters/train.log 2>&1
echo "train done $(date)"
n=2
for step in 0002826 0005652 0008478; do
  $PY lora/benchmark.py --name "exp${n}_epoch$((n-1))" --adapter "lora/adapters/${step}_adapters.safetensors" > "lora/adapters/bench_exp${n}.log" 2>&1
  echo "exp${n} done $(date)"
  n=$((n+1))
done
$PY lora/compare.py | tee lora/results/comparison.txt
echo "all done $(date)"
