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

import copy
import time
from typing import Any, Tuple

import chex
import flax
import hydra
import jax
import jax.numpy as jnp
import optax
from colorama import Fore, Style
from flax.core.frozen_dict import FrozenDict
from jax import tree
from jumanji.types import TimeStep
from omegaconf import DictConfig, OmegaConf
from typing_extensions import NamedTuple

from mava.evaluator import get_eval_fn, make_ff_eval_act_fn
from mava.networks import FeedForwardActor as Actor
from mava.networks import FeedForwardValueNet as Critic
from mava.systems.ppo.types import AdvEWMAParams, OptStates, PPOTransition
from mava.types import (
    ActorApply,
    CriticApply,
    Done,
    ExperimentOutput,
    LearnerFn,
    MarlEnv,
    Metrics,
    State,
)
from mava.utils import make_env as environments
from mava.utils.checkpointing import Checkpointer
from mava.utils.config import check_total_timesteps
from mava.utils.ewma.adv_ewma import normalise_advantages, update_adv_ewma_parameters
from mava.utils.ewma.rescale_parameters import (
    rescale_adam_lr,
    rescale_adv_beta,
    rescale_parameters_with_batch_size_change,
)
from mava.utils.ewma.weights_ewma import proximal_policy_ewma_update
from mava.utils.jax_utils import (
    add_batch_dim,
    merge_leading_dims,
    unreplicate_batch_dim,
    unreplicate_n_dims,
)
from mava.utils.logger import LogEvent, MavaLogger
from mava.utils.multistep import calculate_gae
from mava.utils.network_utils import get_action_head
from mava.utils.training import make_learning_rate
from mava.wrappers.episode_metrics import get_final_step_metrics


class Params(NamedTuple):
    """Parameters of an actor-critic with proximal policy network."""

    actor_params: FrozenDict
    proximal_params: FrozenDict
    critic_params: FrozenDict


class EWMAParams(NamedTuple):
    """EWMA params for updating the proximal policy"""

    w: jax.Array


class LearnerState(NamedTuple):
    """State of the learner."""

    params: Params
    opt_states: OptStates
    key: chex.PRNGKey
    env_state: State
    timestep: TimeStep
    dones: Done
    ewma_params: EWMAParams
    adv_ewma_params: AdvEWMAParams


def get_learner_fn(
    env: MarlEnv,
    apply_fns: Tuple[ActorApply, CriticApply],
    update_fns: Tuple[optax.TransformUpdateFn, optax.TransformUpdateFn],
    config: DictConfig,
) -> LearnerFn[LearnerState]:
    """Get the learner function."""
    # Get apply and update functions for actor and critic networks.
    actor_apply_fn, critic_apply_fn = apply_fns
    actor_update_fn, critic_update_fn = update_fns

    def _update_step(learner_state: LearnerState, _: Any) -> Tuple[LearnerState, Tuple]:
        """A single update of the network.

        This function steps the environment and records the trajectory batch for
        training. It then calculates advantages and targets based on the recorded
        trajectory and updates the actor and critic networks based on the calculated
        losses.

        Args:
        ----
            learner_state (NamedTuple):
                - params (Params): The current model parameters.
                - opt_states (OptStates): The current optimizer states.
                - key (PRNGKey): The random number generator state.
                - env_state (State): The environment state.
                - prev_timestep (TimeStep): The previous environment timestep.
            _ (Any): The current metrics info.

        """

        def _env_step(
            learner_state: LearnerState, _: Any
        ) -> Tuple[LearnerState, Tuple[PPOTransition, Metrics]]:
            """Step the environment."""
            (
                params,
                opt_states,
                key,
                env_state,
                prev_timestep,
                prev_done,
                ewma_params,
                adv_ewma_params,
            ) = learner_state

            # Select action
            key, policy_key = jax.random.split(key)
            actor_policy = actor_apply_fn(params.actor_params, prev_timestep.observation)
            value = critic_apply_fn(params.critic_params, prev_timestep.observation)

            action = actor_policy.sample(seed=policy_key)
            log_prob = actor_policy.log_prob(action)

            # Step environment
            env_state, timestep = jax.vmap(env.step, in_axes=(0, 0))(env_state, action)

            done = timestep.last().repeat(env.num_agents).reshape(config.arch.num_envs, -1)
            transition = PPOTransition(
                prev_done, action, value, timestep.reward, log_prob, prev_timestep.observation
            )
            learner_state = LearnerState(
                params, opt_states, key, env_state, timestep, done, ewma_params, adv_ewma_params
            )
            metrics = timestep.extras["episode_metrics"] | timestep.extras["env_metrics"]
            return learner_state, (transition, metrics)

        # Step environment for rollout length
        learner_state, (traj_batch, episode_metrics) = jax.lax.scan(
            _env_step, learner_state, None, config.system.rollout_length
        )

        # Calculate advantage
        (
            params,
            opt_states,
            key,
            env_state,
            final_timestep,
            final_done,
            ewma_params,
            adv_ewma_params,
        ) = learner_state
        final_val = critic_apply_fn(params.critic_params, final_timestep.observation)

        advantages, targets = calculate_gae(
            traj_batch, final_val, final_done, config.system.gamma, config.system.gae_lambda
        )

        # Advantage moments over the full iteration batch (all update batches and devices),
        # so every replica shares the same normalisation statistics.
        adv_mean = jax.lax.pmean(jnp.mean(advantages), axis_name="batch")
        adv_mean = jax.lax.pmean(adv_mean, axis_name="device")
        adv_var = jax.lax.pmean(jnp.mean(jnp.square(advantages - adv_mean)), axis_name="batch")
        adv_var = jax.lax.pmean(adv_var, axis_name="device")
        adv_count = advantages.size * config.system.update_batch_size * len(jax.devices())

        # Update the EWMA with this batch first, then normalise with the updated moments.
        adv_ewma_params = update_adv_ewma_parameters(adv_ewma_params, adv_mean, adv_var, adv_count)
        advantages = normalise_advantages(adv_ewma_params, advantages)

        def _update_epoch(update_state: Tuple, _: Any) -> Tuple:
            """Update the network for a single epoch."""

            def _update_minibatch(train_state: Tuple, batch_info: Tuple) -> Tuple:
                """Update the network for a single minibatch."""
                params, opt_states, key, ewma_params, adv_ewma_params = train_state
                traj_batch, advantages, targets = batch_info

                def _actor_loss_fn(
                    actor_params: FrozenDict,
                    proximal_params: FrozenDict,
                    traj_batch: PPOTransition,
                    gae: jax.Array,
                    key: chex.PRNGKey,
                ) -> Tuple:
                    """Calculate the actor loss."""
                    # Rerun network
                    actor_policy = actor_apply_fn(actor_params, traj_batch.obs)
                    log_prob = actor_policy.log_prob(traj_batch.action)

                    if config.system.use_proximal_ewma:
                        proximal_policy = actor_apply_fn(proximal_params, traj_batch.obs)
                        proximal_log_prob = proximal_policy.log_prob(traj_batch.action)
                    else:
                        proximal_log_prob = traj_batch.log_prob

                    proximal_weight = jnp.exp(proximal_log_prob - traj_batch.log_prob)

                    # Calculate actor loss
                    ratio = jnp.exp(log_prob - proximal_log_prob)
                    actor_loss1 = ratio * gae
                    actor_loss2 = (
                        jnp.clip(
                            ratio,
                            1.0 - config.system.clip_eps,
                            1.0 + config.system.clip_eps,
                        )
                        * gae
                    )
                    actor_loss = -jnp.minimum(actor_loss1, actor_loss2) * proximal_weight
                    actor_loss = actor_loss.mean()
                    # Fraction of samples where the current/proximal ratio is clipped.
                    clip_frac = jnp.mean(jnp.abs(ratio - 1.0) > config.system.clip_eps)
                    # The seed will be used in the TanhTransformedDistribution:
                    entropy = actor_policy.entropy(seed=key).mean()

                    total_actor_loss = actor_loss - config.system.ent_coef * entropy
                    return total_actor_loss, (actor_loss, entropy, clip_frac)

                def _critic_loss_fn(
                    critic_params: FrozenDict,
                    traj_batch: PPOTransition,
                    targets: jax.Array,
                ) -> Tuple:
                    """Calculate the critic loss."""
                    # Rerun network
                    value = critic_apply_fn(critic_params, traj_batch.obs)

                    value_losses = jnp.square(value - targets)
                    value_loss = 0.5 * value_losses.mean()

                    total_value_loss = config.system.vf_coef * value_loss
                    return total_value_loss, value_loss

                # Calculate actor loss
                key, entropy_key = jax.random.split(key)
                actor_grad_fn = jax.value_and_grad(_actor_loss_fn, has_aux=True)
                actor_loss_info, actor_grads = actor_grad_fn(
                    params.actor_params, params.proximal_params, traj_batch, advantages, entropy_key
                )

                # Calculate critic loss
                critic_grad_fn = jax.value_and_grad(_critic_loss_fn, has_aux=True)
                value_loss_info, critic_grads = critic_grad_fn(
                    params.critic_params, traj_batch, targets
                )

                # Compute the parallel mean (pmean) over the batch.
                # This pmean could be a regular mean as the batch axis is on the same device.
                actor_grads, actor_loss_info = jax.lax.pmean(
                    (actor_grads, actor_loss_info), axis_name="batch"
                )
                # pmean over devices.
                actor_grads, actor_loss_info = jax.lax.pmean(
                    (actor_grads, actor_loss_info), axis_name="device"
                )

                critic_grads, value_loss_info = jax.lax.pmean(
                    (critic_grads, value_loss_info), axis_name="batch"
                )
                # pmean over devices.
                critic_grads, value_loss_info = jax.lax.pmean(
                    (critic_grads, value_loss_info), axis_name="device"
                )

                # Update params and optimiser state
                actor_updates, actor_new_opt_state = actor_update_fn(
                    actor_grads, opt_states.actor_opt_state
                )
                actor_new_params = optax.apply_updates(params.actor_params, actor_updates)

                critic_updates, critic_new_opt_state = critic_update_fn(
                    critic_grads, opt_states.critic_opt_state
                )
                critic_new_params = optax.apply_updates(params.critic_params, critic_updates)

                new_proximal_params, w_new = proximal_policy_ewma_update(
                    params.proximal_params,
                    actor_new_params,
                    ewma_params.w,
                    config.system.beta_prox,
                )

                new_params = Params(actor_new_params, new_proximal_params, critic_new_params)
                new_opt_state = OptStates(actor_new_opt_state, critic_new_opt_state)
                new_ewma_params = EWMAParams(w_new)

                actor_loss, (_, entropy, clip_frac) = actor_loss_info
                value_loss, unscaled_value_loss = value_loss_info

                total_loss = actor_loss + value_loss
                loss_info = {
                    "total_loss": total_loss,
                    "value_loss": unscaled_value_loss,
                    "actor_loss": actor_loss,
                    "entropy": entropy,
                    "clip_frac": clip_frac,
                    # EWMA advantage std used for normalisation this iteration.
                    "adv_std": jnp.sqrt(adv_ewma_params.running_var),
                }
                return (
                    new_params,
                    new_opt_state,
                    entropy_key,
                    new_ewma_params,
                    adv_ewma_params,
                ), loss_info

            (
                params,
                opt_states,
                traj_batch,
                advantages,
                targets,
                key,
                ewma_params,
                adv_ewma_params,
            ) = update_state
            key, shuffle_key, entropy_key = jax.random.split(key, 3)

            # Shuffle data and create minibatches
            batch_size = config.system.rollout_length * config.arch.num_envs
            permutation = jax.random.permutation(shuffle_key, batch_size)
            batch = (traj_batch, advantages, targets)
            batch = tree.map(lambda x: merge_leading_dims(x, 2), batch)
            shuffled_batch = tree.map(lambda x: jnp.take(x, permutation, axis=0), batch)
            minibatches = tree.map(
                lambda x: jnp.reshape(x, (config.system.num_minibatches, -1, *x.shape[1:])),
                shuffled_batch,
            )

            # Update minibatches
            (params, opt_states, entropy_key, ewma_params, adv_ewma_params), loss_info = (
                jax.lax.scan(
                    _update_minibatch,
                    (params, opt_states, entropy_key, ewma_params, adv_ewma_params),
                    minibatches,
                )
            )

            update_state = (
                params,
                opt_states,
                traj_batch,
                advantages,
                targets,
                key,
                ewma_params,
                adv_ewma_params,
            )
            return update_state, loss_info

        update_state = (
            params,
            opt_states,
            traj_batch,
            advantages,
            targets,
            key,
            ewma_params,
            adv_ewma_params,
        )

        # Update epochs
        update_state, loss_info = jax.lax.scan(
            _update_epoch, update_state, None, config.system.ppo_epochs
        )

        params, opt_states, traj_batch, advantages, targets, key, ewma_params, adv_ewma_params = (
            update_state
        )
        learner_state = LearnerState(
            params,
            opt_states,
            key,
            env_state,
            final_timestep,
            final_done,
            ewma_params,
            adv_ewma_params,
        )
        return learner_state, (episode_metrics, loss_info)

    def learner_fn(learner_state: LearnerState) -> ExperimentOutput[LearnerState]:
        """Learner function.

        This function represents the learner, it updates the network parameters
        by iteratively applying the `_update_step` function for a fixed number of
        updates. The `_update_step` function is vectorized over a batch of inputs.

        Args:
        ----
            learner_state (NamedTuple):
                - params (Params): The initial model parameters.
                - opt_states (OptStates): The initial optimizer state.
                - key (chex.PRNGKey): The random number generator state.
                - env_state (LogEnvState): The environment state.
                - timesteps (TimeStep): The initial timestep in the initial trajectory.

        """
        batched_update_step = jax.vmap(_update_step, in_axes=(0, None), axis_name="batch")

        learner_state, (episode_info, loss_info) = jax.lax.scan(
            batched_update_step, learner_state, None, config.system.num_updates_per_eval
        )
        return ExperimentOutput(
            learner_state=learner_state,
            episode_metrics=episode_info,
            train_metrics=loss_info,
        )

    return learner_fn


def learner_setup(
    env: MarlEnv, keys: jax.Array, config: DictConfig
) -> Tuple[LearnerFn[LearnerState], Actor, LearnerState]:
    """Initialise learner_fn, network, optimiser, environment and states."""
    # Get available TPU cores.
    n_devices = len(jax.devices())

    # Get number of agents.
    config.system.num_agents = env.num_agents

    # PRNG keys.
    key, actor_net_key, critic_net_key = keys

    # Update params for ewma
    new_actor_lr, new_adam_beta_1, new_adam_beta_2, new_beta_prox, rescale_factor = (
        rescale_parameters_with_batch_size_change(
            config.system.original_batch_size,
            config.system.new_batch_size,
            config.system.actor_lr,
            config.system.adam_beta_1,
            config.system.adam_beta_2,
            config.system.beta_prox,
        )
    )

    new_critic_lr = rescale_adam_lr(config.system.critic_lr, rescale_factor)

    # The advantage EWMA is pinned to a fixed reference batch size rather than to
    # original_batch_size, so runs at the same batch size get the same adv_beta whether their
    # other hyperparameters were scaled up or down. Defaults to original_batch_size.
    if config.system.adv_norm_reference_batch_size is None:
        config.system.adv_norm_reference_batch_size = config.system.original_batch_size
    adv_beta = rescale_adv_beta(
        config.system.adv_norm_reference_batch_size / config.system.new_batch_size
    )

    config.system.actor_lr = new_actor_lr
    config.system.critic_lr = new_critic_lr
    config.system.adam_beta_1 = new_adam_beta_1
    config.system.adam_beta_2 = new_adam_beta_2
    config.system.beta_prox = new_beta_prox
    config.system.adv_beta = adv_beta
    config.system.batch_rescale_factor = rescale_factor

    # Define network and optimiser.
    actor_torso = hydra.utils.instantiate(config.network.actor_network.pre_torso)
    action_head, _ = get_action_head(env.action_spec)
    actor_action_head = hydra.utils.instantiate(action_head, action_dim=env.action_dim)
    critic_torso = hydra.utils.instantiate(config.network.critic_network.pre_torso)

    actor_network = Actor(torso=actor_torso, action_head=actor_action_head)
    critic_network = Critic(torso=critic_torso)

    actor_lr = make_learning_rate(config.system.actor_lr, config)
    critic_lr = make_learning_rate(config.system.critic_lr, config)

    actor_optim = optax.adam(
        learning_rate=actor_lr,
        b1=config.system.adam_beta_1,
        b2=config.system.adam_beta_2,
        eps=1e-8,
    )
    critic_optim = optax.adam(
        learning_rate=critic_lr,
        b1=config.system.adam_beta_1,
        b2=config.system.adam_beta_2,
        eps=1e-8,
    )

    # Initialise observation with obs of all agents.
    obs = env.observation_spec.generate_value()
    init_x = add_batch_dim(obs)

    # Initialise actor params and optimiser state.
    actor_params = actor_network.init(actor_net_key, init_x)
    actor_opt_state = actor_optim.init(actor_params)

    # Initialise critic params and optimiser state.
    critic_params = critic_network.init(critic_net_key, init_x)
    critic_opt_state = critic_optim.init(critic_params)

    # Pack params.
    params = Params(actor_params, copy.deepcopy(actor_params), critic_params)

    # Pack apply and update functions.
    apply_fns = (actor_network.apply, critic_network.apply)
    update_fns = (actor_optim.update, critic_optim.update)

    # Get batched iterated update and replicate it to pmap it over cores.
    learn = get_learner_fn(env, apply_fns, update_fns, config)
    learn = jax.pmap(learn, axis_name="device")

    # Initialise environment states and timesteps: across devices and batches.
    key, *env_keys = jax.random.split(
        key, n_devices * config.system.update_batch_size * config.arch.num_envs + 1
    )
    env_states, timesteps = jax.vmap(env.reset, in_axes=(0))(
        jnp.stack(env_keys),
    )
    reshape_states = lambda x: x.reshape(
        (n_devices, config.system.update_batch_size, config.arch.num_envs) + x.shape[1:]
    )
    # (devices, update batch size, num_envs, ...)
    env_states = tree.map(reshape_states, env_states)
    timesteps = tree.map(reshape_states, timesteps)

    # Load model from checkpoint if specified.
    if config.logger.checkpointing.load_model:
        loaded_checkpoint = Checkpointer(
            model_name=config.logger.system_name,
            **config.logger.checkpointing.load_args,  # Other checkpoint args
        )
        # Restore the learner state from the checkpoint
        restored_params, _ = loaded_checkpoint.restore_params(input_params=params)
        # Update the params
        params = restored_params

    # Define params to be replicated across devices and batches.
    dones = jnp.zeros(
        (config.arch.num_envs, config.system.num_agents),
        dtype=bool,
    )
    key, step_keys = jax.random.split(key)
    opt_states = OptStates(actor_opt_state, critic_opt_state)

    # Initialise EWMA params as scalar arrays so they can be broadcast and replicated.
    ewma_params = EWMAParams(w=jnp.array(1.0, dtype=jnp.float32))

    adv_ewma_params = AdvEWMAParams(
        s0=jnp.array(0.0, dtype=jnp.float32),
        s1=jnp.array(0.0, dtype=jnp.float32),
        s2=jnp.array(0.0, dtype=jnp.float32),
        beta=jnp.array(adv_beta, dtype=jnp.float32),
        running_mean=jnp.array(0.0, dtype=jnp.float32),
        running_var=jnp.array(0.0, dtype=jnp.float32),
    )

    replicate_learner = (params, opt_states, step_keys, dones, ewma_params, adv_ewma_params)

    # Duplicate learner for update_batch_size.
    broadcast = lambda x: jnp.broadcast_to(x, (config.system.update_batch_size, *x.shape))
    replicate_learner = tree.map(broadcast, replicate_learner)

    # Duplicate learner across devices.
    replicate_learner = flax.jax_utils.replicate(replicate_learner, devices=jax.devices())

    # Initialise learner state.
    params, opt_states, step_keys, dones, ewma_params, adv_ewma_params = replicate_learner

    init_learner_state = LearnerState(
        params, opt_states, step_keys, env_states, timesteps, dones, ewma_params, adv_ewma_params
    )

    return learn, actor_network, init_learner_state


def run_experiment(_config: DictConfig) -> float:
    """Runs experiment."""
    _config.logger.system_name = "ff_ippo_ewma"
    config = copy.deepcopy(_config)

    n_devices = len(jax.devices())

    # num_envs is per (device, update batch), so the global batch spans all of them.
    config.system.new_batch_size = (
        n_devices * config.system.update_batch_size * config.arch.num_envs
    )

    # Create the enviroments for train and eval.
    env, eval_env = environments.make(config)

    # PRNG keys.
    key, key_e, actor_net_key, critic_net_key = jax.random.split(
        jax.random.PRNGKey(config.system.seed), num=4
    )

    # Setup learner.
    learn, actor_network, learner_state = learner_setup(
        env, (key, actor_net_key, critic_net_key), config
    )

    # Setup evaluator.
    # One key per device for evaluation.
    eval_keys = jax.random.split(key_e, n_devices)
    eval_act_fn = make_ff_eval_act_fn(actor_network.apply, config)
    evaluator = get_eval_fn(eval_env, eval_act_fn, config, absolute_metric=False)

    # Calculate total timesteps.
    config = check_total_timesteps(config)
    assert (
        config.system.num_updates > config.arch.num_evaluation
    ), "Number of updates per evaluation must be less than total number of updates."

    # Minibatches are drawn from shuffled transitions, so only the total number of
    # transitions per update needs to split evenly (allows num_envs down to 1).
    num_transitions = config.system.rollout_length * config.arch.num_envs
    assert (
        num_transitions % config.system.num_minibatches == 0
    ), "rollout_length * num_envs must be divisible by number of minibatches."

    # Calculate number of updates per evaluation.
    config.system.num_updates_per_eval = config.system.num_updates // config.arch.num_evaluation
    steps_per_rollout = (
        n_devices
        * config.system.num_updates_per_eval
        * config.system.rollout_length
        * config.system.update_batch_size
        * config.arch.num_envs
    )

    # Logger setup
    logger = MavaLogger(config)
    logger.log_config(OmegaConf.to_container(config, resolve=True))

    # Set up checkpointer
    save_checkpoint = config.logger.checkpointing.save_model
    if save_checkpoint:
        checkpointer = Checkpointer(
            metadata=config,  # Save all config as metadata in the checkpoint
            model_name=config.logger.system_name,
            **config.logger.checkpointing.save_args,  # Checkpoint args
        )

    # Run experiment for a total number of evaluations.
    max_episode_return = -jnp.inf
    best_params = None
    for eval_step in range(config.arch.num_evaluation):
        # Train.
        start_time = time.time()

        learner_output = learn(learner_state)
        jax.block_until_ready(learner_output)

        # Log the results of the training.
        elapsed_time = time.time() - start_time
        t = int(steps_per_rollout * (eval_step + 1))
        episode_metrics, ep_completed = get_final_step_metrics(learner_output.episode_metrics)
        episode_metrics["steps_per_second"] = steps_per_rollout / elapsed_time

        # Separately log timesteps, actoring metrics and training metrics.
        logger.log({"timestep": t}, t, eval_step, LogEvent.MISC)
        if ep_completed:  # only log episode metrics if an episode was completed in the rollout.
            logger.log(episode_metrics, t, eval_step, LogEvent.ACT)
        # Train metrics are averaged over the logging window, which would hide the
        # iteration-to-iteration oscillation in adv_std, so also log its range.
        train_metrics = learner_output.train_metrics
        train_metrics["adv_std_min"] = jnp.min(train_metrics["adv_std"])
        train_metrics["adv_std_max"] = jnp.max(train_metrics["adv_std"])
        logger.log(train_metrics, t, eval_step, LogEvent.TRAIN)

        # Prepare for evaluation.
        trained_params = unreplicate_batch_dim(learner_state.params.actor_params)
        key_e, *eval_keys = jax.random.split(key_e, n_devices + 1)
        eval_keys = jnp.stack(eval_keys)
        eval_keys = eval_keys.reshape(n_devices, -1)
        # Evaluate.
        eval_metrics = evaluator(trained_params, eval_keys, {})
        logger.log(eval_metrics, t, eval_step, LogEvent.EVAL)
        episode_return = jnp.mean(eval_metrics["episode_return"])

        if save_checkpoint:
            # Save checkpoint of learner state
            checkpointer.save(
                timestep=steps_per_rollout * (eval_step + 1),
                unreplicated_learner_state=unreplicate_n_dims(learner_output.learner_state),
                episode_return=episode_return,
            )

        if config.arch.absolute_metric and max_episode_return <= episode_return:
            best_params = copy.deepcopy(trained_params)
            max_episode_return = episode_return

        # Update runner state to continue training.
        learner_state = learner_output.learner_state

    # Record the performance for the final evaluation run.
    eval_performance = float(jnp.mean(eval_metrics[config.env.eval_metric]))

    # Measure absolute metric.
    if config.arch.absolute_metric:
        abs_metric_evaluator = get_eval_fn(eval_env, eval_act_fn, config, absolute_metric=True)
        eval_keys = jax.random.split(key, n_devices)

        eval_metrics = abs_metric_evaluator(best_params, eval_keys, {})

        t = int(steps_per_rollout * (eval_step + 1))
        logger.log(eval_metrics, t, eval_step, LogEvent.ABSOLUTE)

    # Stop the logger.
    logger.stop()

    return eval_performance


@hydra.main(
    config_path="../../../configs/default",
    config_name="ff_ippo_ewma.yaml",
    version_base="1.2",
)
def hydra_entry_point(cfg: DictConfig) -> float:
    """Experiment entry point."""
    # Allow dynamic attributes.
    OmegaConf.set_struct(cfg, False)

    # Run experiment.
    eval_performance = run_experiment(cfg)
    print(f"{Fore.CYAN}{Style.BRIGHT}IPPO experiment completed{Style.RESET_ALL}")
    return eval_performance


if __name__ == "__main__":
    hydra_entry_point()
