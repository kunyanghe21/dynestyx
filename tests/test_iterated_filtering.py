import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
import pytest
from jax import random
from scipy.special import logsumexp

import dynestyx as dsx


def model(p):
    return dsx.DynamicalModel(
        initial_condition=dist.Delta(p[:1], event_dim=1),
        state_evolution=lambda x, u, t_now, t_next: dist.Delta(
            x + (t_next - t_now) * p[1] + u, event_dim=1
        ),
        observation_model=lambda x, u, t: dist.Normal(x + u, 0.7).to_event(1),
        control_dim=1,
        t0=0,
    )


def test_swarm_and_weights_match_direct_if2():
    # The first coordinate is initial-only and remains paired with its state.
    # The second is perturbed at transitions. Controls vary across observations.
    n, passes = 11, 2
    times = np.array([0.0, 1.0, 3.0], dtype=np.float32)
    u = np.array([0.2, -0.3, 0.1], dtype=np.float32)
    y = np.array([0.4, 0.1, 1.5], dtype=np.float32)
    initial = jnp.array([0.3, 0.2])
    first_sd = jnp.array([0.4, 0.0])
    step_sd = jnp.array([0.0, 0.3])
    key = random.key(43)
    result = dsx.iterated_filtering(
        model,
        initial,
        obs_times=times,
        obs_values=y[:, None],
        ctrl_values=u,
        key=key,
        n_particles=n,
        n_iterations=passes,
        initial_perturbation_scale=first_sd,
        perturbation_scale=step_sd,
        cooling_rate=0.8,
    )

    def ancestors(logw, key):
        draws = (np.arange(n) + float(random.uniform(key))) / n
        return np.searchsorted(np.cumsum(np.exp(logw - logsumexp(logw))), draws)

    p = np.broadcast_to(initial, (n, 2))
    history, ll_history = [np.asarray(initial)], []
    for m, k in enumerate(random.split(key, passes)):
        noise_key, _, filter_key, final_key = random.split(k, 4)
        p = np.asarray(p + first_sd * 0.8**m * random.normal(noise_key, (n, 2)))
        x = p[:, 0]
        keys = random.split(filter_key, len(times))
        ll = 0.0
        logw = np.zeros(n)
        for i in range(len(times)):
            if i:
                split = random.split(keys[i - 1], n + 1)
                parents = ancestors(logw, split[0])
                z = np.array(
                    [random.normal(random.split(k)[0], (2,)) for k in split[1:]]
                )
                p = np.asarray(p[parents] + step_sd * 0.8 ** (m + i / len(times)) * z)
                x = x[parents] + (times[i] - times[i - 1]) * p[:, 1] + u[i - 1]
            logw = -0.5 * ((y[i] - x - u[i]) / 0.7) ** 2 - np.log(
                0.7 * np.sqrt(2 * np.pi)
            )
            ll += logsumexp(logw) - np.log(n)
        p = p[ancestors(logw, final_key)]
        history.append(p.mean(axis=0))
        ll_history.append(ll)
    np.testing.assert_allclose(result.parameter_swarm, p, atol=2e-6)
    np.testing.assert_allclose(result.parameter_history, history, atol=2e-6)
    np.testing.assert_allclose(result.perturbed_logliks, ll_history, atol=2e-6)
    assert result.completed_iterations == passes


@pytest.mark.parametrize("passes", [0, 2])
def test_returns_initial_parameters_when_no_pass_succeeds(passes):
    p = jnp.array([0.3, 0.2])
    result = dsx.iterated_filtering(
        model,
        p,
        obs_times=jnp.array([0.0]),
        obs_values=jnp.array([[jnp.inf]]),
        key=random.key(0),
        n_particles=5,
        n_iterations=passes,
        perturbation_scale=0.2,
    )
    assert result.completed_iterations == 0
    np.testing.assert_array_equal(result.parameters, p)
    np.testing.assert_array_equal(result.parameter_swarm, np.tile(p, (5, 1)))


def test_finite_score_for_discarded_terminal_state():
    def factory(p):
        return dsx.DynamicalModel(
            initial_condition=dist.Delta(jnp.zeros(1), event_dim=1),
            state_evolution=lambda x, u, t_now, t_next: dist.Delta(
                jnp.full_like(x, jnp.nan), event_dim=1
            ),
            observation_model=lambda x, u, t: dist.Normal(
                jnp.where(jnp.isfinite(x), x, p), 1.0
            ).to_event(1),
            t0=0,
        )

    result = dsx.iterated_filtering(
        factory,
        jnp.array([1.0]),
        obs_times=jnp.arange(2.0),
        obs_values=jnp.zeros((2, 1)),
        key=random.key(0),
        n_particles=5,
        n_iterations=2,
        perturbation_scale=0.0,
    )
    assert result.completed_iterations == 2
    np.testing.assert_allclose(result.perturbed_logliks, -np.log(2 * np.pi) - 0.5)
    np.testing.assert_array_equal(result.parameter_swarm, np.ones((5, 1)))
