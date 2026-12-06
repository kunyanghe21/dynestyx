"""Fit and score the same three Dacca starts as pypomp/quant RUN_LEVEL=2."""

import csv
import json
from pathlib import Path
import sys

import dynestyx as dsx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.special import logsumexp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from compare import loglik
from dacca_continuous import DATA, NAMES, make_model

FIXED = {"rho", "c", "alpha", "delta", "Y_0"}
IVPS = ["S_0", "I_0", "R1_0", "R2_0", "R3_0"]
POSITIVE = ["gamma", "epsilon", "m", "sigma", "tau"]
FREE = [n for n in NAMES if n not in FIXED]
FIDX = np.asarray([NAMES.index(n) for n in FREE])
IVIDX = np.asarray([FREE.index(n) for n in IVPS])
PIDX = np.asarray([FREE.index(n) for n in POSITIVE])
PROCESS = jnp.asarray([0.0 if n in IVPS else 0.02 for n in FREE])
INITIAL = jnp.asarray([0.16 if n in IVPS else 0.02 for n in FREE])


def to_est(theta):
    p = np.array(theta[FIDX], copy=True)
    p[PIDX] = np.log(p[PIDX])
    p[IVIDX] = np.log(p[IVIDX] / p[IVIDX].sum())
    p[FREE.index("beta_trend")] *= 100
    return jnp.asarray(p, dtype=jnp.float32)


def from_est(p):
    values = p.at[PIDX].set(jnp.exp(p[PIDX]))
    values = values.at[IVIDX].set(jax.nn.softmax(p[IVIDX]))
    values = values.at[FREE.index("beta_trend")].set(p[FREE.index("beta_trend")] / 100)
    return jnp.asarray(DATA["theta_published"][0], dtype=p.dtype).at[FIDX].set(values)


def model_factory(p):
    return make_model(from_est(p))


@jax.jit
def fit(p, key):
    return dsx.iterated_filtering(
        model_factory,
        p,
        obs_times=jnp.arange(1, 601, dtype=jnp.float32),
        obs_values=jnp.asarray(DATA["ys"], dtype=jnp.float32)[:, None],
        key=key,
        n_particles=500,
        n_iterations=5,
        perturbation_scale=PROCESS,
        initial_perturbation_scale=INITIAL,
        cooling_rate=0.8 ** (1 / 50),
    )


def logmean_se(ll):
    ll = np.asarray(ll, dtype=float)
    value = float(logsumexp(ll) - np.log(len(ll)))
    loo = np.asarray(
        [logsumexp(np.delete(ll, i)) - np.log(len(ll) - 1) for i in range(len(ll))]
    )
    return value, float(np.sqrt(len(ll) - 1) * loo.std())


def main():
    starts = DATA["thetas"][:3]
    with (HERE / "pypomp_level2.csv").open() as f:
        reference = list(csv.DictReader(f))
    _, fit_key = jax.random.split(jax.random.split(jax.random.key(631409))[0])
    fit_keys = jax.random.split(fit_key, len(starts))
    histories, endpoints, lls = [], [], []
    for i, theta in enumerate(starts):
        result = jax.block_until_ready(fit(to_est(theta), fit_keys[i]))
        if int(result.completed_iterations) != 5:
            raise RuntimeError(f"IF2 stopped early for start {i}")
        endpoints.append(np.asarray(from_est(result.parameters)))
        histories.append(np.asarray(result.parameter_history))
        lls.append(np.asarray(result.perturbed_logliks))
        print("fit", i, "five completed passes", flush=True)
    np.savez(
        HERE / "dynestyx_fit.npz",
        parameter_names=NAMES,
        estimation_names=FREE,
        starts=starts,
        endpoints=endpoints,
        estimation_history=histories,
        perturbed_logliks=lls,
        fit_keys=jax.random.key_data(fit_keys),
    )
    rows = []
    with (HERE / "fixed_pf.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["start", "stage", "replicate", "key0", "key1", "loglik"])
        for i, start in enumerate(starts):
            keys = jax.random.split(jax.random.fold_in(jax.random.key(271828), i), 5)
            row = {"start": i}
            other = np.asarray([float(reference[i][n]) for n in NAMES])
            for name, theta in [
                ("before", start),
                ("dynestyx", endpoints[i]),
                ("pypomp", other),
            ]:
                model = make_model(theta)
                values = []
                for j, key in enumerate(keys):
                    val = float(loglik(model, key))
                    if not np.isfinite(val):
                        raise ValueError(
                            f"Nonfinite ordinary PF score for {name} {i} {j}"
                        )
                    values.append(val)
                    writer.writerow(
                        [
                            i,
                            name,
                            j,
                            *np.asarray(jax.random.key_data(key)).tolist(),
                            val,
                        ]
                    )
                    f.flush()
                row[name], row[name + "_se"] = logmean_se(values)
                print(i, name, row[name], row[name + "_se"], flush=True)
            row["pypomp_own_pf"] = float(reference[i]["logLik"])
            rows.append(row)
    (HERE / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
