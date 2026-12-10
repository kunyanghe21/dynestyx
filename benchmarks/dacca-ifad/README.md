# IFAD-0.97 for cholera in Dhaka

We fitted the model to 600 monthly death counts using the 100 starting points from the PyPOMP benchmark. Each fit used 5,000 particles for 175 IF2 iterations followed by 400 Adam steps with a resampling discount of 0.97.

| Log-likelihood | Dynestyx | PyPOMP |
| --- | ---: | ---: |
| Median across 100 fits | −3744.43 | −3744.40 |
| Best fit, independently re-evaluated | −3744.03 | −3744.26 |

We scored each fit with 36 particle filters, averaging the likelihoods before taking the log. We ran 36 fresh filters at the best fit (Monte Carlo SE 0.17). The PyPOMP values come from the first IFAD-0.97 row in the [published comparison](https://github.com/pypomp/dmop/blob/024afacd75c6e471cdb16bf5cd1b53d3f4e5dec9/imgs/precise_table.tex).

![Median particle-filter log-likelihood and 10th–90th percentiles during IF2 and Adam, with the PyPOMP final median for comparison](trace.png)

The panels use different vertical scales. Each iterate uses one filter and each stage endpoint uses 36. The median over all 100 starts was −7,457 before the first IF2 iteration. Adam improved the score at 99 starts. Start 53 finished at −24,868. The [scores for each start](scores.csv) give the log-likelihood and Monte Carlo SE after each stage.
