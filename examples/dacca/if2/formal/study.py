"""Dynestyx replication of the standard-effort IF2 row in the DMOP paper."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import dynestyx as dsx
import jax
import jax.numpy as jnp
import numpy as np
from dynestyx.inference.integrations.cuthbert.discrete_filter import (
    compute_cuthbert_filter,
)

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1])]
from run import DATA, FREE, INITIAL, NAMES, PROCESS, from_est, logmean_se, to_est
import dacca
import dacca_continuous

PARTICLES = 5_000
PASSES = 1_950
REPS = 36
COOLING = 0.8 ** (1 / 150)
RESULTS = Path(os.environ.get("RESULTS", HERE / "results"))
PAPER = {"maximum": -3749.00, "reevaluated": -3748.97, "median": -3754.24}


def starts():
    with np.load(HERE / "starts.npz") as data:
        np.testing.assert_array_equal(data["names"], NAMES)
        natural = data["natural"]
        assert natural.shape == (100, len(NAMES))
        np.testing.assert_array_equal(natural[:36], DATA["thetas"])
        estimate = jnp.stack([to_est(row) for row in natural])
        np.testing.assert_allclose(estimate, data["estimation"], atol=2e-6, rtol=1e-6)
    return natural, estimate


def keys(seed, ids):
    return jax.vmap(lambda i: jax.random.fold_in(jax.random.key(seed), i))(
        jnp.asarray(ids)
    )


def grid(months):
    return dict(
        obs_times=jnp.arange(1, months + 1, dtype=jnp.float32),
        obs_values=jnp.asarray(DATA["ys"][:months], dtype=jnp.float32)[:, None],
    )


def fit_batch(model, months, particles, passes):
    def one(p, key):
        fit = dsx.iterated_filtering(
            lambda q: model(from_est(q)),
            p,
            key=key,
            **grid(months),
            n_particles=particles,
            n_iterations=passes,
            perturbation_scale=PROCESS,
            initial_perturbation_scale=INITIAL,
            cooling_rate=COOLING,
            resampling="systematic",
        )
        return (
            from_est(fit.parameters),
            fit.parameter_history,
            fit.perturbed_logliks,
            fit.completed_iterations,
        )

    return jax.jit(jax.vmap(one))


def pf_batch(model, months, particles):
    config = dsx.configs.PFConfig(
        n_particles=particles,
        ess_threshold_ratio=1.0,
        resampling_method=dsx.configs.PFResamplingConfig(base_method="systematic"),
    )

    def one(theta, key):
        return compute_cuthbert_filter(model(theta), config, key, **grid(months))[0]

    return jax.jit(jax.vmap(one))


def save(path, **data):
    temp = path.with_suffix(".tmp.npz")
    np.savez(temp, **data)
    os.replace(temp, path)


def smoke(model, estimate, args):
    batch = args.batch
    k = keys(993, np.arange(batch))
    fn = fit_batch(model, args.months, args.particles, 1)
    for i in range(2):
        tick = time.monotonic()
        ep, _, ll, completed = jax.block_until_ready(fn(estimate[:batch], k))
        if (
            not np.all(np.asarray(completed) == 1)
            or not np.isfinite(np.asarray(ll)).all()
        ):
            raise RuntimeError("Preflight IF2 failed")
        print(
            json.dumps(
                dict(
                    phase="pilot",
                    solver=args.solver,
                    batch=batch,
                    particles=args.particles,
                    months=args.months,
                    call=i + 1,
                    seconds=time.monotonic() - tick,
                    endpoint0=float(ep[0, 0]),
                )
            ),
            flush=True,
        )
    if args.check_pf:
        pts = jnp.stack([from_est(p) for p in estimate[:batch]])
        values = pf_batch(model, args.months, args.particles)(pts, k)
        cfg = dsx.configs.PFConfig(
            n_particles=args.particles,
            crn_seed=k[0],
            ess_threshold_ratio=1.0,
            resampling_method=dsx.configs.PFResamplingConfig(base_method="systematic"),
        )
        with dsx.Filter(filter_config=cfg):
            public = dsx.condition(
                "dacca", model(pts[0]), **grid(args.months)
            ).marginal_loglik
        np.testing.assert_allclose(np.asarray(values)[0], public, rtol=1e-5, atol=1e-4)
        print("PF interface check", float(values[0]), float(public), flush=True)


def artifact(start, name):
    return RESULTS / f"{start:03d}-{name}.npz"


def fit(model, estimate, ids):
    ids = np.asarray([i for i in ids if not artifact(i, "fit").exists()], dtype=int)
    if not len(ids):
        return []
    batch = fit_batch(model, 600, PARTICLES, PASSES)
    k = keys(741, ids)
    ep, histories, ll, completed = map(np.asarray, batch(estimate[ids], k))
    failed = []
    for i, start in enumerate(ids):
        if (
            completed[i] != PASSES
            or not np.isfinite(ep[i]).all()
            or not np.isfinite(histories[i]).all()
            or not np.isfinite(ll[i]).all()
        ):
            failed.append((int(start), int(completed[i])))
            continue
        save(
            artifact(start, "fit"),
            start=start,
            endpoint=ep[i],
            history=histories[i],
            perturbed_logliks=ll[i],
            fit_key=jax.random.key_data(k[i]),
            completed=completed[i],
            parameters=NAMES,
            estimation_names=FREE,
        )
    return failed


def score(theta, start, stage, rep_batch, fn):
    path = artifact(start, stage)
    if path.exists():
        with np.load(path) as cache:
            return logmean_se(cache["loglik"])
    seed = {"before": 1761, "after": 1762, "winner": 1763}[stage]
    k = keys(seed, REPS * start + np.arange(REPS))
    if REPS % rep_batch:
        raise ValueError("rep-batch must divide 36")
    pts = jnp.broadcast_to(jnp.asarray(theta), (rep_batch, len(theta)))
    values = np.concatenate(
        [np.asarray(fn(pts, k[j : j + rep_batch])) for j in range(0, REPS, rep_batch)]
    )
    if values.shape != (REPS,) or not np.isfinite(values).all():
        raise RuntimeError(f"Ordinary PF failed for {start} {stage}")
    save(
        path,
        start=start,
        stage=stage,
        theta=theta,
        loglik=values,
        keys=jax.random.key_data(k),
    )
    return logmean_se(values)


def monitor(start, history, pf, width):
    """One ordinary PF at each incoming swarm mean, as in Kevin's monitored fit."""
    path = artifact(start, "monitor")
    if path.exists():
        return
    k = keys(1764, PASSES * start + np.arange(PASSES))
    theta = jax.vmap(from_est)(jnp.asarray(history[:-1]))
    if theta.shape != (PASSES, len(NAMES)) or PASSES % width:
        raise ValueError("Invalid IF2 monitor history or batch width")
    values = np.concatenate(
        [
            np.asarray(pf(theta[j : j + width], k[j : j + width]))
            for j in range(0, PASSES, width)
        ]
    )
    if not np.isfinite(values).all():
        raise RuntimeError(f"Nonfinite ordinary PF monitor for start {start}")
    save(path, start=start, loglik=values, keys=jax.random.key_data(k))


def summary(n, pf):
    rows = []
    for i in range(100):
        with np.load(artifact(i, "fit")) as f:
            if f["completed"] != PASSES:
                raise RuntimeError(f"Start {i} did not finish")
        row = {"start": i}
        for stage in ("before", "after"):
            with np.load(artifact(i, stage)) as f:
                row[stage], row[stage + "_mcse"] = logmean_se(f["loglik"])
        with np.load(artifact(i, "monitor")) as m:
            if m["loglik"].shape != (PASSES,):
                raise RuntimeError(f"Incomplete IF2 monitor for start {i}")
        rows.append(row)
    best = max(rows, key=lambda x: x["after"])
    winner = best["start"]
    with np.load(artifact(winner, "fit")) as f:
        fresh, se = score(f["endpoint"], winner, "winner", n, pf)
    result = dict(
        starts=len(rows),
        particles=PARTICLES,
        passes=PASSES,
        repeats=REPS,
        monitors_per_pass=1,
        winner=winner,
        improved_starts=sum(r["after"] > r["before"] for r in rows),
        winner_before=best["before"],
        before_median=float(np.median([r["before"] for r in rows])),
        median=float(np.median([r["after"] for r in rows])),
        maximum=best["after"],
        reevaluated=fresh,
        reevaluated_mcse=se,
        kevin_paper=PAPER,
        rows=rows,
    )
    report = [
        "# Dacca 的 IF2 对照",
        "",
        f"100 个起点，各 {PASSES:,} 轮，每轮 {PARTICLES:,} 个粒子。"
        f"每个起点拟合前后分别做 {REPS} 次独立 PF。"
        f"其中 {result['improved_starts']} 个起点的 log-likelihood 估计上升。",
        "",
        "| Log-likelihood | Dynestyx | Kevin 论文 | 差值 |",
        "|---|---:|---:|---:|",
        f"| 拟合前中位数 | {result['before_median']:.2f} | — | — |",
    ]
    for label, name in (
        ("拟合后中位数", "median"),
        ("拟合后最大值", "maximum"),
        ("最佳点独立复评", "reevaluated"),
    ):
        value, reference = result[name], PAPER[name]
        report.append(
            f"| {label} | {value:.2f} | {reference:.2f} | {value - reference:+.2f} |"
        )
    report.extend(
        [
            "",
            f"本次最佳起点是 {winner}（从 0 编号）。其拟合前 log-likelihood 为 "
            f"{best['before']:.2f}，最佳点独立复评的 Monte Carlo 标准误为 {se:.2f}。",
            "",
            "[Kevin 的原始结果表](https://github.com/pypomp/dmop/blob/024afacd75c6e471cdb16bf5cd1b53d3f4e5dec9/imgs/precise_table.tex)",
        ]
    )
    (RESULTS / "comparison.md").write_text("\n".join(report) + "\n")
    tmp = RESULTS / "summary.tmp"
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, RESULTS / "summary.json")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pilot", "shard", "summary"))
    parser.add_argument(
        "--solver", choices=("continuous", "grid"), default="continuous"
    )
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--months", type=int, default=600)
    parser.add_argument("--particles", type=int, default=PARTICLES)
    parser.add_argument("--rep-batch", type=int, default=6)
    parser.add_argument("--check-pf", action="store_true")
    args = parser.parse_args()
    model = (dacca_continuous if args.solver == "continuous" else dacca).make_model
    print("Device", jax.devices(), "JAX", jax.__version__, flush=True)
    natural, estimate = starts()
    RESULTS = RESULTS / args.solver
    RESULTS.mkdir(parents=True, exist_ok=True)
    if args.mode == "pilot":
        smoke(model, estimate, args)
    elif args.mode == "shard":
        ids = np.arange(args.first, min(100, args.first + args.batch))
        pf = pf_batch(model, 600, PARTICLES)
        for i in ids:
            print(
                i,
                "before",
                score(natural[i], i, "before", args.rep_batch, pf),
                flush=True,
            )
        failed = fit(model, estimate, ids)
        for i in ids:
            if not artifact(i, "fit").exists():
                continue
            with np.load(artifact(i, "fit")) as f:
                endpoint = f["endpoint"]
                history = f["history"]
            print(
                i, "after", score(endpoint, i, "after", args.rep_batch, pf), flush=True
            )
            monitor(i, history, pf, 25)
        if failed:
            raise RuntimeError(f"Incomplete IF2 fits (start, completed): {failed}")
    else:
        summary(args.rep_batch, pf_batch(model, 600, PARTICLES))
