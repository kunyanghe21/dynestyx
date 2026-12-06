"""Compare the public Dynestyx PF with Kevin Tan's archived CPU validation runs."""

import csv
import json
from pathlib import Path

import dynestyx as dsx
import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import t

from dacca import DATA, make_model

HERE = Path(__file__).resolve().parent
J = 1_000
SEED = 20261204


def loglik(model, key):
    config = dsx.configs.PFConfig(
        n_particles=J,
        crn_seed=key,
        ess_threshold_ratio=1.0,
        resampling_method=dsx.configs.PFResamplingConfig(base_method="systematic"),
    )
    with dsx.Filter(filter_config=config):
        fit = dsx.condition(
            "dacca", model,
            obs_times=jnp.arange(1, len(DATA["ys"]) + 1, dtype=jnp.float32),
            obs_values=jnp.asarray(DATA["ys"], dtype=jnp.float32)[:, None],
        )
    return fit.marginal_loglik


def summarize(values, baseline):
    n = len(values)
    mean = float(np.mean(values))
    sd = float(np.std(values, ddof=1))
    k = baseline["replicates"]
    v1, v2 = sd**2 / n, baseline["sd"]**2 / k
    se = (v1 + v2)**0.5
    df = (v1 + v2)**2 / (v1**2/(n-1) + v2**2/(k-1))
    difference = mean - baseline["mean"]
    width = float(t.ppf(0.975, df)) * se
    return dict(dynestyx_mean=mean, dynestyx_sd=sd, dynestyx_mcse=sd/n**0.5,
                kevin_mean=baseline["mean"], kevin_sd=baseline["sd"], n=n,
                difference=difference, difference_mcse=se,
                difference_ci95=[difference-width, difference+width])


def main():
    baseline = json.loads((HERE / "reference.json").read_text())
    params = [DATA["theta_published"][0], *DATA["thetas"][:3]]
    cases = ["published", "start_0", "start_1", "start_2"]
    summary = {}
    with (HERE / "replicates.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["parameter_set", "replicate", "key_0", "key_1", "loglik"])
        for row, (case, theta) in enumerate(zip(cases, params, strict=True)):
            ref = baseline["cases"][case]
            keys = jax.random.split(jax.random.fold_in(jax.random.key(SEED), row), ref["replicates"])
            model = make_model(theta)
            values = []
            for i, key in enumerate(keys):
                value = float(loglik(model, key))
                if not np.isfinite(value):
                    raise ValueError(f"Non-finite log-likelihood: {case}, replicate {i}")
                values.append(value)
                writer.writerow([case, i, *np.asarray(jax.random.key_data(key)).tolist(), value])
                out.flush()
                if i == 0 or (i+1) % 20 == 0:
                    print(case, i+1, value, flush=True)
            summary[case] = summarize(values, ref)
            print(json.dumps(summary[case]), flush=True)
    (HERE / "results.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
