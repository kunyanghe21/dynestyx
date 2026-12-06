"""A monthly Dynestyx PF with substep covariates in the native SDE path solver."""

import math

import diffrax
import dynestyx as dsx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpyro.distributions as dist
from dynestyx.solvers import solve_sde_state_path
from jax.tree_util import Partial
from numpyro.distributions import constraints

from dacca import DATA, INDEX, NAMES, STATES, DeathObservation, initial_state


def drift(theta, years_per_step, x, u, t):
    s, i, y, _, r1, r2, r3, _ = x
    trend, dpopdt, pop = u[:3]
    beta = jnp.exp(theta[INDEX["beta_trend"]] * trend + u[3:] @ theta[6:12])
    omega = jnp.exp(u[3:] @ theta[22:28])
    infections = (omega + beta * (i / pop) ** theta[INDEX["alpha"]]) * s
    c, delta, rho = theta[INDEX["c"]], theta[INDEX["delta"]], theta[INDEX["rho"]]
    loss = theta[INDEX["m"]] * i
    recovery = theta[INDEX["gamma"]] * i
    rate = 3 * theta[INDEX["epsilon"]]
    return years_per_step * jnp.stack([
        dpopdt + delta * (pop - s) - infections + rate * r3 + rho * y,
        c * infections - loss - delta * i - recovery,
        (1 - c) * infections - (delta + rho) * y,
        loss,
        recovery - (rate + delta) * r1,
        rate * (r1 - r2) - delta * r2,
        rate * (r2 - r3) - delta * r3,
        0.0,
    ])


def diffusion(theta, years_per_step, x, u, t):
    c = theta[INDEX["c"]]
    loading = theta[INDEX["sigma"]] * x[0] * (x[1] / u[2]) ** theta[INDEX["alpha"]]
    direction = jnp.array([-1, c, 1 - c, 0, 0, 0, 0, 0])
    return (jnp.sqrt(years_per_step) * loading * direction)[:, None]


class DaccaEuler(diffrax.Euler):
    """Apply the benchmark's compartment and count updates after each Euler step."""

    def step(self, terms, t0, t1, y0, args, solver_state, made_jump):
        y, error, dense, solver_state, result = super().step(
            terms, t0, t1, y0, args, solver_state, made_jump
        )
        y = jnp.r_[jnp.maximum(y[:-1], 0), y[-1] + jnp.any(y[:-1] < 0)]
        return y, error, dict(dense, y1=y), solver_state, result


class MonthEndSDE(dist.Distribution):
    support = constraints.real_vector
    pytree_data_fields = ("evolution", "start", "t_now", "t_next")

    def __init__(self, evolution, start, t_now, t_next):
        self.evolution, self.start = evolution, start
        self.t_now, self.t_next = t_now, t_next
        super().__init__(batch_shape=(), event_shape=(len(STATES),))

    def sample(self, key, sample_shape=()):
        if sample_shape:
            keys = jax.random.split(key, math.prod(sample_shape))
            return jax.vmap(self.sample)(keys).reshape(sample_shape + self.event_shape)
        ev = self.evolution
        grid_start = ev.ctrl_times[0]
        start = grid_start + self.t_now * ev.steps_per_month
        steps = start + jnp.arange(ev.steps_per_month + 1, dtype=self.start.dtype)
        return solve_sde_state_path(
            ev.sde,
            source="diffrax",
            initial_state=self.start.at[STATES.index("Mn")].set(0),
            t0=start,
            path_times=(grid_start + self.t_next * ev.steps_per_month)[None],
            ctrl_times=ev.ctrl_times,
            ctrl_values=ev.ctrl_values,
            diffeqsolve_settings=dict(
                solver=DaccaEuler(),
                stepsize_controller=diffrax.StepTo(ts=steps),
                dt0=None,
                max_steps=ev.steps_per_month,
            ),
            key=key,
            tol_vbt=0.25,
        )[0]


class MonthlyEvolution(dsx.DiscreteTimeStateEvolution):
    sde: dsx.DynamicalModel
    ctrl_times: jax.Array
    ctrl_values: jax.Array
    steps_per_month: int = eqx.field(static=True)

    def __call__(self, x, u, t_now, t_next):
        return MonthEndSDE(self, x, t_now, t_next)


def make_model(theta=None, *, dtype=jnp.float32):
    """Construct the monthly PF model for Kevin's regular Euler grid."""
    theta = jnp.asarray(DATA["theta_published"][0] if theta is None else theta, dtype)
    if theta.shape != (len(NAMES),):
        raise ValueError(f"Expected {len(NAMES)} parameters in NAMES order.")
    nstep, dt = DATA["nstep"], DATA["dt"]
    if not (np.all(nstep == nstep[0]) and np.all(dt == dt[0])):
        raise ValueError("This example uses the benchmark's regular Euler grid.")
    # Solver time is measured in Euler steps. All covariate knots are exactly
    # representable in float32. Ending at zero also preserves the solver's
    # small positive extension of the final control knot in float32.
    h = jnp.asarray(dt[0], dtype)
    covariates = jnp.asarray(DATA["covars"], dtype)
    ctrl_times = jnp.arange(1 - len(covariates), 1, dtype=dtype)
    x0 = initial_state(theta)
    obs = DeathObservation(theta)
    sde = dsx.DynamicalModel(
        initial_condition=dist.Delta(x0, event_dim=1),
        state_evolution=dsx.ContinuousTimeStateEvolution(
            drift=Partial(drift, theta, h),
            diffusion=dsx.FullDiffusion(Partial(diffusion, theta, h), bm_dim=1),
        ),
        observation_model=obs, control_dim=covariates.shape[1], t0=ctrl_times[0],
    )
    evolution = MonthlyEvolution(sde, ctrl_times, covariates, int(nstep[0]))
    return dsx.DynamicalModel(
        initial_condition=evolution(x0, None, 0, 1),
        state_evolution=evolution, observation_model=obs, t0=1.0,
    )
