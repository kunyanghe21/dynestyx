"""Compare Dynestyx month-end distributions to the pinned quant NumPy reference."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from dacca import DATA, NAMES, STATES, make_model


def native_path(theta, keys, model_factory=make_model):
    model = model_factory(theta, dtype=jnp.float64)
    first = model.initial_condition.sample(keys[0])

    def advance(state, step):
        month, key = step
        next_state = model.state_evolution(state, None, month - 1, month).sample(key)
        return next_state, next_state

    months = jnp.arange(1, len(keys) + 1)
    _, rest = jax.lax.scan(advance, first, (months[1:], keys[1:]))
    states = jnp.concatenate([first[None], rest])
    weights = jax.vmap(
        lambda x, t, y: model.observation_model(x, None, t).log_prob(y[None])
    )(states, months, jnp.asarray(DATA["ys"]))
    return states, weights


def path_solver_normals(keys, steps):
    import diffrax

    def monthly_draws(key, start):
        bm = diffrax.VirtualBrownianTree(
            start, start + steps, tol=0.25, shape=(1,), key=jax.random.split(key)[0]
        )
        return jax.vmap(lambda t: bm.evaluate(t, t + 1)[0])(start + jnp.arange(steps))

    starts = jnp.arange(-len(keys), 0, dtype=jnp.float64) * steps
    return jax.jit(jax.vmap(monthly_draws))(keys, starts)


def main(quant_dacca, continuous=False):
    import dacca_common
    from dacca_numpy import Dacca

    if not jax.config.x64_enabled:
        raise ValueError("Run the shared-noise diagnostic with JAX_ENABLE_X64=1.")
    here = Path(__file__).resolve().parent
    digest = json.loads((here / "reference.json").read_text())["input_sha256"]
    for path in (quant_dacca / "inputs.npz", here / "inputs.npz"):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    inputs = dacca_common.load_inputs(theta_set="published")
    assert inputs['T'] == 600 and inputs['nstep_const'] == 20
    keys = jax.random.split(jax.random.key(812), inputs['T'])
    if continuous:
        from dacca_continuous import make_model as make_continuous_model
        normals = np.asarray(path_solver_normals(keys, inputs['nstep_const']))
        model_path = jax.jit(lambda theta, keys: native_path(theta, keys, make_continuous_model))
    else:
        normals = np.asarray(jax.vmap(lambda k: jax.random.normal(k, (20,), dtype=jnp.float64))(keys))
        model_path = jax.jit(native_path)
    for name, theta in [('published', DATA['theta_published'][0]), ('start_0', DATA['thetas'][0])]:
        states, weights = map(np.asarray, model_path(jnp.asarray(theta), keys))
        oracle = Dacca(dict(zip(NAMES, theta, strict=True)), inputs)
        x = oracle.rinit(1)
        ref_states, ref_weights = [], []
        for month, noise in enumerate(normals):
            draws = iter(noise)
            x = oracle.interval(x, month, lambda n: np.full(n, next(draws)))
            ref_states.append([x[s][0] for s in STATES])
            ref_weights.append(oracle.dmeas(DATA['ys'][month], x['Mn'], x['count'])[0])
        np.testing.assert_allclose(states, ref_states, rtol=2e-9, atol=2e-8)
        np.testing.assert_allclose(weights, ref_weights, rtol=2e-9, atol=2e-8)
        relative = np.max(np.abs(states - np.asarray(ref_states)) / np.maximum(1, np.abs(ref_states)))
        print(name, '600 month ends, 12,000 Euler steps;',
              'max scaled state error', relative, 'max log-score error', np.max(np.abs(weights-ref_weights)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_dir", type=Path, help="quant/tests/library_comparison/dacca")
    parser.add_argument("--continuous", action="store_true", help="check the continuous-time path solver")
    args = parser.parse_args()
    ref = args.reference_dir.resolve()
    sys.path.insert(0, str(ref))
    main(ref, continuous=args.continuous)
