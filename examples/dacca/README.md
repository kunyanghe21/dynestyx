# Dhaka cholera model

The [benchmark data](https://github.com/pypomp/quant/tree/526402cd49a84ffd21b4bfea385b33eefcf19f03/tests/library_comparison/dacca) contain 600 monthly observations and the covariates used in 20 Euler steps per month. Both implementations return a Dynestyx `DynamicalModel` and update the bootstrap particle filter once per month.

- [Fixed-grid Euler](dacca.py) uses the benchmark's tabulated steps and covariates.
- [Continuous-time model](dacca_continuous.py) passes the covariates as controls to the Dynestyx SDE solver.

With Dynestyx installed, run the particle filter at the published parameters from this directory.

```python
import jax
from compare import loglik
from dacca import make_model

print(loglik(make_model(), jax.random.key(42)))
```

The fixed-grid filter used 1,000 particles and systematic resampling. At the published parameters, the mean of 100 replicate log-likelihood estimates was −3749.632 for Dynestyx and −3749.707 for PyPOMP. The Monte Carlo standard error of the difference was 0.25. [Summary](validation/results.json) · [PF replicates](validation/replicates.csv)

Run `python compare.py` to repeat the four parameter comparisons. To compare simulated paths under the same noise draws, run `JAX_ENABLE_X64=1 python check_path.py /path/to/quant/tests/library_comparison/dacca` with the pinned benchmark checkout. Add `--continuous` to check the continuous-time solver.

The data and model follow the original [PyPOMP benchmark](https://github.com/pypomp/quant/tree/526402cd49a84ffd21b4bfea385b33eefcf19f03/tests/library_comparison/dacca). Its license notices are included in [LICENSE](LICENSE) and [LICENSE-PyPOMP](LICENSE-PyPOMP).
