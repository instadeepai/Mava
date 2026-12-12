#!/usr/bin/env bash
# Learning-rate sweep for FF-IPPO EWMA on SMACv2 5 units with 1 env (c = 1).
# All learning rates run concurrently on one GPU, each capped at 19% of GPU memory.
# The advantage-norm EWMA uses a 64-env reference (adv_beta = 63/65), so its effective sample
# size matches the 64-env sweep and results can later be scaled up to 64 envs.
set -euo pipefail

# Paths below are relative to the repo root, one level above experiment_scripts/.
cd "$(dirname "$0")/.."

NUM_ENVS=1
LEARNING_RATES=(1.5625e-5 3.125e-5 6.25e-5 1.25e-4 2.5e-4)
SWEEP_NAME="lr_sweep_${NUM_ENVS}env"
LOG_DIR="logs/${SWEEP_NAME}"
mkdir -p "$LOG_DIR"

# Keep preallocation on but give each process a fixed slice so all runs fit on one GPU.
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.19

pids=()
for lr in "${LEARNING_RATES[@]}"; do
    python mava/systems/ppo/anakin/ff_ippo_ewma.py \
        env=smax \
        env.scenario.task_name=smacv2_5_units \
        arch.num_envs=$NUM_ENVS \
        arch.num_evaluation=125 \
        system.update_batch_size=1 \
        system.original_batch_size=1 \
        system.adv_norm_reference_batch_size=64 \
        system.num_updates=78125 \
        system.actor_lr=$lr \
        system.critic_lr=$lr \
        logger.loggers.json.enabled=True \
        logger.loggers.json.path="${SWEEP_NAME}/lr_${lr}" \
        "$@" \
        > "$LOG_DIR/lr_${lr}.log" 2>&1 &
    pids+=($!)
    echo "Started lr=$lr (pid $!), logging to $LOG_DIR/lr_${lr}.log"
done

failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
exit $failed
