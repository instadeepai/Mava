# Copyright 2022 InstaDeep Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import jax
import jax.numpy as jnp

from mava.systems.ppo.types import AdvEWMAParams


def update_adv_ewma_parameters(
    current_ewma_params: AdvEWMAParams, mean: jax.Array, var: jax.Array, n: int
) -> AdvEWMAParams:
    """Update the advantage EWMA with the mean, variance and count of a new batch.

    The moments are passed in rather than computed here so the caller can reduce them
    across vmap/pmap axes first, giving statistics over the full iteration batch.
    """
    old_s0 = current_ewma_params.s0
    old_s1 = current_ewma_params.s1
    old_s2 = current_ewma_params.s2
    beta = current_ewma_params.beta

    new_s0 = beta * old_s0 + n
    new_s1 = beta * old_s1 + n * mean
    new_s2 = beta * old_s2 + n * (var + mean**2)

    new_running_mean = new_s1 / new_s0
    # Clamp at 0: float32 cancellation can make this slightly negative, giving NaNs in sqrt.
    new_running_var = jnp.maximum(new_s2 / new_s0 - new_running_mean**2, 0.0)

    new_ewma_params = AdvEWMAParams(
        s0=new_s0,
        s1=new_s1,
        s2=new_s2,
        beta=beta,
        running_mean=new_running_mean,
        running_var=new_running_var,
    )

    return new_ewma_params


def normalise_advantages(
    ewma_params: AdvEWMAParams, advantages: jax.Array, eps: float = 1e-8
) -> jax.Array:
    new_advantages = (advantages - ewma_params.running_mean) / (
        jnp.sqrt(ewma_params.running_var) + eps
    )

    return new_advantages
