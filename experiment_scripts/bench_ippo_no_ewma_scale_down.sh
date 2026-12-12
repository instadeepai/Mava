#!/usr/bin/env bash
# No-EWMA ablation of the batch-size invariance benchmark on SMACv2 5 units: scale DOWN from 64
# envs. Identical to bench_ippo_ewma_scale_down.sh except that the proximal-policy EWMA is turned
# off (system.use_proximal_ewma=False). The actor loss is then PPO's standard clipped objective
# against the behaviour policy, which tests whether the decoupled objective is what makes the
# scaling batch-size invariant. All other invariance rules stay on: starting from the learning
# rate tuned at 64 envs (original_batch_size=64), the learning rate and Adam betas are rescaled
# and the advantage-normalisation EWMA keeps its 64-env reference as the number of envs, and so
# the batch size, shrinks from 64 to 1 (on one GPU). beta_prox is still rescaled and logged, but
# it has no effect.
# Every run is 9,994,240 env steps (num_envs * num_updates * rollout_length 128) with 122
# evaluations and the absolute metric. Runs go strictly one at a time, because parallel runs
# flood the GPU.
#
# Each finished run's marl-eval JSON is saved as
#   results/json/<BENCH_NAME>/<BENCH_NAME>_envs<N>_seed<S>.json
# A failed run keeps its partial results/json/<BENCH_NAME>/<run name>/metrics.json and its log.
# A rerun skips runs whose JSON already exists, so it resumes after an interruption; delete a
# run's JSON to run it again.
set -euo pipefail

# Paths below are relative to the repo root, one level above experiment_scripts/.
cd "$(dirname "$0")/.."

BENCH_NAME="scale_down_from_64envs_no_ewma"
REFERENCE_NUM_ENVS=64
REFERENCE_LR=2e-3  # Best learning rate from the 64-env sweep (lr_sweep_64envs).
NUM_ENVS_LIST=(64 32 16 8 4 2 1)
# Seeds to run, space-separated; set SEEDS (e.g. SEEDS=0) to run a subset.
read -ra SEEDS <<< "${SEEDS:-0 1 2}"
# Updates per run for each number of envs, so every run sees the same number of env steps.
declare -A NUM_UPDATES=([1]=78080 [2]=39040 [4]=19520 [8]=9760 [16]=4880 [32]=2440 [64]=1220)

RESULTS_ROOT="results"
JSON_DIR="${RESULTS_ROOT}/json/${BENCH_NAME}"
LOG_DIR="logs/${BENCH_NAME}"
mkdir -p "$JSON_DIR" "$LOG_DIR"

failed=0
for seed in "${SEEDS[@]}"; do
    for num_envs in "${NUM_ENVS_LIST[@]}"; do
        run_name="${BENCH_NAME}_envs${num_envs}_seed${seed}"
        json_file="${JSON_DIR}/${run_name}.json"
        log_file="${LOG_DIR}/${run_name}.log"
        if [[ -f "$json_file" ]]; then
            echo "Skipping $run_name: $json_file already exists"
            continue
        fi

        echo "Running $run_name, logging to $log_file"
        # Keep going if one run fails so the remaining runs still happen.
        if python mava/systems/ppo/anakin/ff_ippo_ewma.py \
            env=smax \
            env.scenario.task_name=smacv2_5_units \
            arch.num_envs=$num_envs \
            arch.num_evaluation=122 \
            arch.absolute_metric=True \
            system.seed=$seed \
            system.rollout_length=128 \
            system.update_batch_size=1 \
            system.total_timesteps=null \
            system.num_updates=${NUM_UPDATES[$num_envs]} \
            system.original_batch_size=$REFERENCE_NUM_ENVS \
            system.adv_norm_reference_batch_size=64 \
            system.actor_lr=$REFERENCE_LR \
            system.critic_lr=$REFERENCE_LR \
            system.use_proximal_ewma=False \
            logger.base_exp_path=$RESULTS_ROOT \
            logger.loggers.json.enabled=True \
            logger.loggers.json.path="${BENCH_NAME}/${run_name}" \
            "$@" \
            > "$log_file" 2>&1; then
            # The JSON logger always writes metrics.json in its own folder, so give it the run's name.
            if mv "${JSON_DIR}/${run_name}/metrics.json" "$json_file" && rmdir "${JSON_DIR}/${run_name}"; then
                echo "Finished $run_name, saved $json_file"
            else
                echo "$run_name finished but its JSON couldn't be moved to $json_file"
                failed=1
            fi
        else
            echo "$run_name failed, see $log_file"
            failed=1
        fi
    done
done
exit $failed
