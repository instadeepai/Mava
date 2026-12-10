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

import math
from typing import Tuple


def rescale_beta_prox(old_beta_prox: float, c: float) -> float:
    new_beta_prox = (c * old_beta_prox) / (1.0 + (c - 1.0) * old_beta_prox)

    return new_beta_prox


def rescale_adam_lr(old_lr: float, c: float) -> float:
    new_lr = old_lr / math.sqrt(c)

    return new_lr


def rescale_parameters_with_batch_size_change(
    original_batch_size: int,
    new_batch_size: int,
    adam_learning_rate: float,
    adam_beta_1: float,
    adam_beta_2: float,
    beta_prox: float,
) -> Tuple[float, float, float, float, float]:
    # Batch size is divided by c (c > 1 means a smaller batch).
    c = original_batch_size / new_batch_size

    new_adam_learning_rate = rescale_adam_lr(adam_learning_rate, c)
    new_adam_beta_1 = adam_beta_1 ** (1.0 / c)
    new_adam_beta_2 = adam_beta_2 ** (1.0 / c)
    new_beta_prox = rescale_beta_prox(beta_prox, c)

    return (new_adam_learning_rate, new_adam_beta_1, new_adam_beta_2, new_beta_prox, c)


def rescale_adv_beta(c: float) -> float:
    # Multiplies the span (1 + beta) / (1 - beta) of a beta = 0 EWMA by c. The span can't go
    # below 1 (the current batch alone), so c < 1 would give a negative, invalid beta.
    if c < 1:
        raise ValueError(
            f"Advantage EWMA rescale factor must be >= 1, got {c}. Set "
            "adv_norm_reference_batch_size to at least the total number of envs."
        )
    new_adv_beta = (c - 1) / (c + 1)

    return new_adv_beta
