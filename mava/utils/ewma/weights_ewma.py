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

from typing import Tuple

import jax
from flax.core.frozen_dict import FrozenDict


def proximal_policy_ewma_update(
    previous_proximal_policy: FrozenDict, new_policy: FrozenDict, w: float, beta_prox: float
) -> Tuple[FrozenDict, float]:
    w_new = 1.0 + beta_prox * w
    new_proximal_policy = jax.tree_util.tree_map(
        lambda new, prev: (1.0 / w_new) * new + beta_prox * (w / w_new) * prev,
        new_policy,
        previous_proximal_policy,
    )

    return new_proximal_policy, w_new
