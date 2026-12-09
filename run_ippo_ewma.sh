#!/usr/bin/env bash
# Smoke run of FF-IPPO EWMA on SMACv2 5 units.
set -euo pipefail

cd "$(dirname "$0")"

python mava/systems/ppo/anakin/ff_ippo_ewma.py \
    env=smax \
    env.scenario.task_name=smacv2_5_units \
    arch.num_envs=8 \
    arch.num_evaluation=50 \
    system.num_updates=500 \
    system.ppo_epochs=1 \
    "$@"
