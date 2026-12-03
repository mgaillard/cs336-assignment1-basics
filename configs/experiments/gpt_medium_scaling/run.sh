# !/bin/bash
#
# Batch-size and learning-rate sweep to determine the best configuration to train gpt_medium.
#
# Run this file with:
# nohup bash configs/experiments/gpt_medium_scaling/run.sh > gpt_medium_scaling_experiments.log 2>&1 &
# And check TensorBoard
#

# Sweep over different learning rates for each batch size configuration at 1B token budget
uv run cs336_basics/train.py --config-name experiments/gpt_medium_scaling/gpt_medium_bs_64_1B_budget --multirun \
  'optim.lr=0.00025,0.0005,0.001,0.005'

uv run cs336_basics/train.py --config-name experiments/gpt_medium_scaling/gpt_medium_bs_128_1B_budget --multirun \
  'optim.lr=0.000707,0.001414,0.00283'

uv run cs336_basics/train.py --config-name experiments/gpt_medium_scaling/gpt_medium_bs_256_1B_budget --multirun \
  'optim.lr=0.001,0.001414,0.002'

uv run cs336_basics/train.py --config-name experiments/gpt_medium_scaling/gpt_medium_bs_512_1B_budget --multirun \
  'optim.lr=0.001,0.001414,0.002'
