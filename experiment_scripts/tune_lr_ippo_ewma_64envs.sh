#!/usr/bin/env bash
# Learning-rate sweep for FF-IPPO EWMA on SMACv2 5 units with 64 envs (c = 1).
# Runs one learning rate at a time so each run has the whole GPU to itself.
set -euo pipefail

# Paths below are relative to the repo root, one level above experiment_scripts/.
cd "$(dirname "$0")/.."

NUM_ENVS=64
LEARNING_RATES=(1.25e-4 2.5e-4 5e-4 1e-3 2e-3)
SWEEP_NAME="lr_sweep_${NUM_ENVS}envs"
LOG_DIR="logs/${SWEEP_NAME}"
mkdir -p "$LOG_DIR"

failed=0
for lr in "${LEARNING_RATES[@]}"; do
    echo "Running lr=$lr, logging to $LOG_DIR/lr_${lr}.log"
    # Keep going if one run fails so the remaining learning rates still run.
    if ! python mava/systems/ppo/anakin/ff_ippo_ewma.py \
        env=smax \
        env.scenario.task_name=smacv2_5_units \
        arch.num_envs=$NUM_ENVS \
        arch.num_evaluation=122 \
        system.update_batch_size=1 \
        system.original_batch_size=64 \
        system.num_updates=1220 \
        system.actor_lr=$lr \
        system.critic_lr=$lr \
        logger.loggers.json.enabled=True \
        logger.loggers.json.path="${SWEEP_NAME}/lr_${lr}" \
        "$@" \
        > "$LOG_DIR/lr_${lr}.log" 2>&1; then
        echo "lr=$lr failed, see $LOG_DIR/lr_${lr}.log"
        failed=1
    fi
done
exit $failed
