"""Dacca as a Dynestyx model, using the pypomp/quant benchmark inputs."""

import math
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from numpyro.distributions import constraints

import dynestyx as dsx

with np.load(Path(__file__).with_name("inputs.npz"), allow_pickle=False) as raw:
    DATA = {name: raw[name] for name in raw.files}
NAMES = DATA["paramnames"].tolist()
STATES = DATA["statenames"].tolist()
INDEX = {name: i for i, name in enumerate(NAMES)}
LTOL = float(np.log(1e-18))


def initial_state(theta):
    """Normalize the initial proportions to the observed population size."""
    proportions = theta[
        jnp.asarray([INDEX[n] for n in ["S_0", "I_0", "Y_0", "R1_0", "R2_0", "R3_0"]])
    ]
    population = jnp.asarray(DATA["covars"][0, 2], theta.dtype)
    p = population * proportions / jnp.sum(proportions)
    return jnp.stack(
        [
            p[0],
            p[1],
            p[2],
            jnp.asarray(0.0, theta.dtype),
            p[3],
            p[4],
            p[5],
            jnp.asarray(0.0, theta.dtype),
        ]
    )


def euler(theta, state, covariates, dt, noise):
    """One Euler step using the supplied standard normal draw."""
    S, infected, Y, deaths, q0, q1, q2, count = state

    def get(name):
        return theta[INDEX[name]]

    trend, dpopdt, pop = covariates[:3]
    seasons = covariates[3:9]
    beta = jnp.exp(get("beta_trend") * trend + jnp.dot(seasons, theta[6:12]))
    omega = jnp.exp(jnp.dot(seasons, theta[22:28]))
    neps = 3 * get("epsilon")
    pass0, pass1, pass2, pass3 = (
        get("gamma") * infected,
        q0 * neps,
        q1 * neps,
        q2 * neps,
    )
    dw = noise * jnp.sqrt(dt)
    effective_I = (infected / pop) ** get("alpha")
    infections = (omega + (beta + get("sigma") * dw / dt) * effective_I) * S
    delta = get("delta")
    disease = get("m") * infected
    next_S = (
        S
        + (dpopdt + delta * pop - infections - delta * S + pass3 + get("rho") * Y) * dt
    )
    next_I = (
        infected + (get("c") * infections - disease - delta * infected - pass0) * dt
    )
    next_Y = Y + ((1 - get("c")) * infections - delta * Y - get("rho") * Y) * dt
    next_q0 = q0 + (pass0 - pass1 - q0 * delta) * dt
    next_q1 = q1 + (pass1 - pass2 - q1 * delta) * dt
    next_q2 = q2 + (pass2 - pass3 - q2 * delta) * dt
    next_deaths = deaths + disease * dt
    unbounded = jnp.stack(
        [next_S, next_I, next_Y, next_deaths, next_q0, next_q1, next_q2]
    )
    next_count = count + jnp.any(unbounded < 0)
    return jnp.r_[jnp.clip(unbounded, 0), next_count]


def observation(theta, state, y):
    """Evaluate the observation log density, including the original floor."""
    deaths, count = state[3], state[7]
    v = theta[INDEX["tau"]] * deaths
    valid = jnp.isfinite(v) & (count <= 0)
    # Safe inactive inputs prevent 0*NaN in vectorized reverse-mode branches.
    mu = jnp.where(valid, deaths, jnp.asarray(1.0, deaths.dtype))
    scale = jnp.where(valid, v, jnp.asarray(1.0, deaths.dtype)) + 1e-18
    z = jnp.clip((y - mu) / scale, -1e10, 1e10)
    normal = -0.5 * jnp.log(2 * jnp.pi) - jnp.log(scale) - 0.5 * z * z
    value = jnp.logaddexp(normal, jnp.asarray(LTOL, deaths.dtype))
    return jnp.where(valid, value, jnp.asarray(LTOL, deaths.dtype))


class MonthEnd(dist.Distribution):
    """Sample the eight states at month end, resetting accumulated deaths once."""

    support = constraints.real_vector
    pytree_data_fields = ("theta", "start", "covariates", "dt")

    def __init__(self, theta, start, covariates, dt):
        self.theta, self.start = theta, start
        self.covariates, self.dt = covariates, dt
        super().__init__(batch_shape=(), event_shape=(len(STATES),))

    def _sample_one(self, key):
        def step(state, inputs):
            covariates, dt, noise = inputs
            return euler(self.theta, state, covariates, dt, noise), None

        noise = jax.random.normal(key, self.dt.shape, dtype=self.theta.dtype)
        start = self.start.at[STATES.index("Mn")].set(0)
        end, _ = jax.lax.scan(step, start, (self.covariates, self.dt, noise))
        return end

    def sample(self, key, sample_shape=()):
        if not sample_shape:
            return self._sample_one(key)
        keys = jax.random.split(key, math.prod(sample_shape))
        return jax.vmap(self._sample_one)(keys).reshape(sample_shape + self.event_shape)

    def log_prob(self, value):
        raise NotImplementedError("The monthly Euler transition provides samples only.")


class MonthlyEvolution(dsx.DiscreteTimeStateEvolution):
    theta: jax.Array
    covariates: jax.Array
    dt: jax.Array

    def __call__(self, x, u, t_now, t_next):
        # Dynestyx receives observation indices 1,...,600. Block zero ends at 1.
        end = jnp.asarray(t_next)
        index = end.astype(jnp.int32) - 1
        invalid = (
            (end != index + 1)
            | (end - t_now != 1)
            | (index < 0)
            | (index >= self.dt.shape[0])
        )
        index = eqx.error_if(
            index, invalid, "Use consecutive 1-based Dhaka month indices."
        )
        return MonthEnd(self.theta, x, self.covariates[index], self.dt[index])


class MonthlyDeaths(dist.Distribution):
    """Original rmeasure sampler and the floored dmeasure score used by the PF."""

    support = constraints.real_vector
    pytree_data_fields = ("theta", "state")

    def __init__(self, theta, state):
        self.theta, self.state = theta, state
        super().__init__(batch_shape=(), event_shape=(1,))

    def log_prob(self, value):
        return observation(self.theta, self.state, jnp.asarray(value)[..., 0])

    def sample(self, key, sample_shape=()):
        deaths = self.state[STATES.index("Mn")]
        noise = jax.random.normal(key, sample_shape + (1,), dtype=self.theta.dtype)
        return deaths + self.theta[INDEX["tau"]] * deaths * noise


class DeathObservation(dsx.ObservationModel):
    theta: jax.Array

    def __call__(self, x, u=None, t=None):
        return MonthlyDeaths(self.theta, x)


def make_model(theta=None, *, dtype=jnp.float32):
    """Use natural-scale parameters in NAMES order; default to the published point."""
    theta = jnp.asarray(
        DATA["theta_published"][0] if theta is None else theta, dtype
    )
    if theta.shape != (len(NAMES),):
        raise ValueError(
            f"Expected {len(NAMES)} natural-scale parameters in NAMES order."
        )
    dt = jnp.asarray(DATA["dt"], dtype=dtype).reshape(-1, 20)
    covariates = jnp.asarray(DATA["covars"][:-1], dtype=dtype).reshape(dt.shape + (-1,))
    evolution = MonthlyEvolution(theta, covariates, dt)
    # The PF weights its initial draw at the first observation without propagating it.
    first_month = MonthEnd(theta, initial_state(theta), covariates[0], dt[0])
    return dsx.DynamicalModel(
        initial_condition=first_month,
        state_evolution=evolution,
        observation_model=DeathObservation(theta),
        t0=1.0,
    )
