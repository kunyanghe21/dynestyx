# Iterated filtering for Dhaka

[`dsx.iterated_filtering`](../../../dynestyx/inference/iterated_filtering.py) perturbs the parameters in each particle and resamples them together with its state using the Cuthbert bootstrap filter. [run.py](run.py) shows the call and the parameter transformations. [study.py](formal/study.py) runs the comparison at the scale used in the [DMOP paper](https://github.com/pypomp/dmop/blob/024afacd75c6e471cdb16bf5cd1b53d3f4e5dec9/code/global_search/mif_search.py).

The experiment used the same 100 starting parameter vectors, 5,000 particles and 1,950 IF2 passes per start. It used the fixed-grid Euler model with 20 steps per month and all 600 monthly observations. Each starting point and endpoint was scored with 36 independent ordinary particle filters. The highest-ranked endpoint was scored again using 36 fresh runs. Each score is the logarithm of the mean likelihood.

| Log-likelihood | Dynestyx | PyPOMP |
| --- | ---: | ---: |
| Median before fitting | −7279.32 | — |
| Median after fitting | −3754.63 | −3754.24 |
| Best endpoint, independently rescored | −3747.66 | −3748.97 |

All 100 Dynestyx endpoints improved on their starting scores. The Monte Carlo standard error of the independent score at the selected Dynestyx endpoint was 0.11. [Per-start scores](formal/published_summary.json) · [PyPOMP reference table](https://github.com/pypomp/dmop/blob/024afacd75c6e471cdb16bf5cd1b53d3f4e5dec9/imgs/precise_table.tex)

With this branch installed, run a small check from this directory.

```sh
python formal/study.py pilot --solver grid --months 4 --particles 16 --batch 2 --check-pf
```

For the full experiment, run each batch of five starts, then score the selected endpoint. The script saves the fit and PF scores under `formal/results/grid/`.

```sh
for first in $(seq 0 5 95); do
    python formal/study.py shard --solver grid --first "$first" --batch 5 || exit 1
done
python formal/study.py summary --solver grid
```
