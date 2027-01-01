# Reflect-R1 · Figures 3 and 5

The upper rows show the original figures from the [ECCV paper](https://media.eventhosts.cc/Conferences/ECCV2026/pdfs/5029.pdf). The lower rows plot measured values from the public runs linked below. The [scripts](scripts/) were written to reproduce these comparisons. The original plotting scripts were not recovered.

## Figure 3

![Figure 3 comparison](Figure3_comparison.png)

Both runs were conducted after publication. The displayed intervals were selected after inspecting the logs. The axes show relative progress within each interval.

| Run | Logged steps | Displayed steps | Horizontal coordinate |
| --- | ---: | ---: | --- |
| [Single-phase training](https://swanlab.cn/@hqy/Reflect-R1-Figure3/v1/71twj4/runs/7fackukt/chart) | 207 | 1–150 | step / 150 |
| [Stage I warm-up](https://swanlab.cn/@hqy/Reflect-R1-Figure3/v1/71twj4/runs/kuz5nmkw/chart) | 743 | 1–96 | (step − 1) / 95 |

[Figure 3 code](scripts/figure3.py) uses normalized exponential moving averages with decay 0.98, starting at the first logged step. The left axis starts at zero. There was no measurement at step zero.

## Figure 5

![Figure 5 comparison](Figure5_comparison.png)

[Figure 5 code](scripts/figure5.py) uses the [public Stage II run](https://swanlab.cn/@hqy/Reflect-R1-Figure5/v1/20kqws/runs/e4ztcqsehzhn31uscil83/chart), sourced from run 9sboe0. Dashboard steps 0–520 correspond to training steps 1–521 of 707 logged steps. Dashboard TWEMA 0.99 uses per-step decay √0.99 for this evenly spaced series. Gray annotations repeat the published wording for comparison.

## Reproduce the comparisons

Use Python 3.12 in a clean environment. From the repository root, run

```sh
python -m pip install -r requirements.txt
python scripts/replot.py --verify
```

The first run retrieves the conference PDF and queries the three public SwanLab runs without credentials. To use an existing conference PDF, add `--paper path/to/5029.pdf`. The upper rows come directly from the PDF. The lower curves are computed solely from the logged scalars.

- [Data loading and smoothing](scripts/inputs.py) checks the step sequence and SHA-256 of each numerical series bundle. It saves all recorded steps of the plotted metrics in `build/inputs/*.csv`. The CSV files include values outside the visible plot ranges. No console logs or run configuration files are saved.
- `ACC_FOR_WANDB/mean` measures training accuracy. `reflect_reward/mean` is the accuracy-related reward. For each column, the smoothed value is the exponentially weighted sum divided by the sum of the weights.
- The [entry point](scripts/replot.py) writes PNG and PDF files under `build/`. The optional `--verify` flag checks every rendered pixel against the repository PNGs. Font and renderer versions can affect pixel matching.

After the default first run, repeat without network access using

```sh
python scripts/replot.py --offline --verify
```

If you supplied a local paper, pass the same `--paper` argument again. Use a new `--out` directory to fetch fresh inputs.
