"""Iterated filtering with the Cuthbert bootstrap particle filter."""

from collections.abc import Callable
from numbers import Integral
from typing import NamedTuple

import jax
import jax.numpy as jnp
from cuthbert.smc import particle_filter
from cuthbertlib.resampling import adaptive
from jax import Array, random
from jax.typing import ArrayLike

from dynestyx.configs.filters import PFConfig
from dynestyx.inference.integrations.cuthbert.discrete_filter import (
    _config_to_filter_kwargs,
    _pf_resampling_fn,
)
from dynestyx.models import DynamicalModel
from dynestyx.utils.validation import _raise_now_or_error_if, _validate_array


class IF2Result(NamedTuple):
    """IF2 estimates and parameter history on the estimation scale.

    `perturbed_logliks` records the log likelihood of the perturbed model.
    Use a separate particle filter to evaluate the fitted parameters.
    """

    parameters: Array
    parameter_swarm: Array
    parameter_history: Array
    perturbed_logliks: Array
    completed_iterations: Array


class IF2:
    """Iterated filtering (IF2) for maximum likelihood estimation.

    Each iteration runs a bootstrap particle filter with randomly perturbed
    parameters. The cooling schedule controls how quickly the perturbations
    shrink ([Ionides et al., 2015](https://doi.org/10.1073/pnas.1410597112)).

    Attributes:
        pf_config (PFConfig): Bootstrap particle filter configuration.
        model (Callable): Maps parameters to a discrete-time `DynamicalModel`.
            Its initial distribution is at the first observation.
    """

    def __init__(self, pf_config: PFConfig, model: Callable[[Array], DynamicalModel]):
        if not isinstance(pf_config, PFConfig):
            raise TypeError("IF2 requires a PFConfig.")
        self.pf_config = pf_config
        self.model = model

    def run(
        self,
        /,
        rng_key: Array,
        initial_parameters: ArrayLike,
        *,
        obs_times: ArrayLike,
        obs_values: ArrayLike,
        n_iterations: int,
        perturbation_scale: ArrayLike,
        initial_perturbation_scale: ArrayLike | None = None,
        cooling_rate: float = 0.9,
        ctrl_values: ArrayLike | None = None,
    ) -> IF2Result:
        """Estimate parameters by iterated filtering.

        The ESS threshold applies between observations. IF2 always resamples
        the parameters at the end of a pass.

        Args:
            rng_key: JAX PRNG key.
            initial_parameters: Scalar or vector on the estimation scale.
            obs_times: Strictly increasing observation times.
            obs_values: Observations at `obs_times`.
            n_iterations: Number of passes through the data.
            perturbation_scale: Standard deviations before each transition.
                Use zero for parameters perturbed only at initialization.
            initial_perturbation_scale: Standard deviations before the initial
                draw. Defaults to `perturbation_scale`.
            cooling_rate: Scales decay by `cooling_rate ** (m + k / T)` at
                observation `k` of `T` in pass `m`, counting from zero.
            ctrl_values: Controls at `obs_times`.

        Returns:
            The last accepted parameter estimates and the iteration history.
        """

        n_particles = self.pf_config.n_particles
        if (
            not isinstance(n_particles, Integral)
            or isinstance(n_particles, bool)
            or n_particles < 1
            or not isinstance(n_iterations, Integral)
            or isinstance(n_iterations, bool)
            or n_iterations < 0
            or not 0 < cooling_rate <= 1
        ):
            raise ValueError(
                "Require n_particles > 0, n_iterations >= 0 and 0 < cooling_rate <= 1."
            )
        theta = _validate_array(initial_parameters, name="initial_parameters")
        if theta.ndim > 1 or not jnp.issubdtype(theta.dtype, jnp.floating):
            raise ValueError(
                "initial_parameters must be a floating-point scalar or vector."
            )
        times = _validate_array(obs_times, name="obs_times")
        ys = jnp.asarray(obs_values)
        if times.ndim != 1 or not times.size or ys.shape[:1] != times.shape:
            raise ValueError(
                "Provide one observation per time on a nonempty 1-D time grid."
            )
        times = _raise_now_or_error_if(
            times,
            jnp.any(times[1:] <= times[:-1]),
            "obs_times must be strictly increasing.",
        )
        model = self.model(theta)
        if model.continuous_time:
            raise ValueError("Discretize the continuous model before running IF2.")
        if model.observation_control_alignment == "previous_transition":
            raise ValueError("IF2 requires same-time observation/control alignment.")
        if model.t0 is not None:
            times = _raise_now_or_error_if(
                times,
                times[0] != model.t0,
                "The initial distribution must be at obs_times[0].",
            )
        if ctrl_values is None:
            controls = jnp.zeros((len(times), model.control_dim), dtype=theta.dtype)
        else:
            controls = jnp.asarray(ctrl_values)
            if model.control_dim == 1 and controls.ndim == 1:
                controls = controls[:, None]
            if controls.shape != (len(times), model.control_dim):
                raise ValueError(
                    "ctrl_values must have shape (n_observations, control_dim)."
                )

        def scale(value):
            value = jnp.broadcast_to(jnp.asarray(value, dtype=theta.dtype), theta.shape)
            return _raise_now_or_error_if(
                value,
                jnp.any((value < 0) | ~jnp.isfinite(value)),
                "Perturbation scales must be finite and nonnegative.",
            )

        process_sd = scale(perturbation_scale)
        initial_sd = (
            process_sd
            if initial_perturbation_scale is None
            else scale(initial_perturbation_scale)
        )
        swarm = jnp.broadcast_to(theta, (n_particles,) + theta.shape)

        def initial(p, k):
            return self.model(p).initial_condition.sample(k)

        def propagate(k, particle, inputs):
            x, p = particle
            t_prev, t, u_prev, _, _, cooling = inputs
            k_noise, k_state = random.split(k)
            p = p + process_sd * cooling * random.normal(
                k_noise, p.shape, dtype=p.dtype
            )
            trans = self.model(p).state_evolution(x, u_prev, t_prev, t)
            return trans.sample(k_state), p

        def weight(previous, particle, inputs):
            x, p = particle
            _, t, _, u, y, _ = inputs
            return jnp.asarray(
                self.model(p).observation_model(x, u, t).log_prob(y)
            ).sum()

        resample = _pf_resampling_fn(_config_to_filter_kwargs(self.pf_config))
        pf = particle_filter.build_filter(
            init_sample=lambda k: (initial(theta, k), theta),
            propagate_sample=propagate,
            log_potential=weight,
            n_filter_particles=n_particles,
            resampling_fn=adaptive.ess_decorator(
                resample, self.pf_config.ess_threshold_ratio
            ),
        )
        fractions = jnp.arange(len(times), dtype=theta.dtype) / len(times)

        def one_pass(swarm, iteration, k):
            k_noise, k_init, k_filter, k_final = random.split(k, 4)
            cooling = cooling_rate ** (iteration + fractions)
            p = swarm + initial_sd * cooling[0] * random.normal(
                k_noise, swarm.shape, dtype=theta.dtype
            )
            xs = jax.vmap(initial)(p, random.split(k_init, n_particles))
            first = (times[0], times[0], controls[0], controls[0], ys[0], cooling[0])
            weights = jax.vmap(lambda x, p: weight(None, (x, p), first))(xs, p)
            # Cuthbert's resamplers return log weights in the default float dtype.
            weights = weights.astype(
                jnp.result_type(weights.dtype, jnp.zeros(()).dtype)
            )
            step_keys = random.split(k_filter, len(times))
            start = pf.filter_prepare(first, key=step_keys[0])._replace(
                particles=(xs, p),
                log_weights=weights,
                log_normalizing_constant=jax.nn.logsumexp(weights)
                - jnp.log(n_particles),
            )

            def step(state, item):
                inputs, step_key = item
                return pf.filter_combine(
                    state, pf.filter_prepare(inputs, key=step_key)
                ), None

            inputs = (
                times[:-1],
                times[1:],
                controls[:-1],
                controls[1:],
                ys[1:],
                cooling[1:],
            )
            final, _ = jax.lax.scan(step, start, (inputs, step_keys[1:]))
            ll = final.log_normalizing_constant
            finite = jnp.isfinite(ll) & jnp.all(jnp.isfinite(final.particles[1]))
            swarm = jax.lax.cond(
                finite,
                lambda: resample(
                    k_final, final.log_weights, final.particles[1], n_particles
                )[2],
                lambda: swarm,
            )
            return swarm, ll, finite

        def iteration(carry, inputs):
            swarm, mean, completed, active = carry
            m, k = inputs
            proposed, ll, valid = jax.lax.cond(
                active,
                lambda: one_pass(swarm, m, k),
                lambda: (
                    swarm,
                    jnp.asarray(jnp.nan, dtype=loglik_dtype),
                    jnp.asarray(False),
                ),
            )
            proposed_mean = proposed.mean(axis=0)
            valid = valid & jnp.all(jnp.isfinite(proposed_mean))
            mean = jnp.where(valid, proposed_mean, mean)
            swarm = jnp.where(valid, proposed, swarm)
            return (swarm, mean, completed + valid, valid), (mean, ll)

        loglik_dtype = jax.eval_shape(one_pass, swarm, 0, rng_key)[1].dtype
        (swarm, mean, completed, _), (history, lls) = jax.lax.scan(
            iteration,
            (swarm, theta, jnp.asarray(0), jnp.asarray(True)),
            (jnp.arange(n_iterations), random.split(rng_key, n_iterations)),
        )
        history = jnp.concatenate([theta[None], history], axis=0)
        return IF2Result(mean, swarm, history, lls, completed)
