# Results: raw numbers

Every number here comes from `python -m src.analysis --csv results`, which reads the 66
JSON logs in `logs/`. Full per-run values are in `runs.csv`, per-config values in `summary.csv`.
Interpretation goes in the paper, not here.

## Definitions
- **val step / train step**: first evaluated step (every 100 steps) with accuracy >= 0.99.
- **gap**: val step - train step (how long generalization lags memorization).
- **median (censored)**: runs that never reach 0.99 count as 100,000. If the median is
  100,000, it is only a lower bound and is written `>100k`.
- **stable**: share of evaluations from the val step until the end of the run (val step +
  2,000 steps) with val accuracy >= 0.99, averaged over the seeds that generalized.
- **min val after**: lowest val accuracy after the val step, over all seeds.

## Exp 1: weight decay at 50% training data (AdamW, 3 seeds)

| wd | reached 99% | median val step | median gap | stable | per seed (val step) |
|----|-------------|-----------------|------------|--------|---------------------|
| 0    | 0/3 | >100k  | -      | -    | never (best 0.92), never (0.67), never (0.76) |
| 0.01 | 2/3 | 91,600 | 85,100 | 0.21 | 79,200, 91,600, never (best 0.986) |
| 0.1  | 3/3 | 20,000 | 19,600 | 0.86 | 16,000, 20,000, 20,000 |
| 0.3  | 3/3 | 6,400  | 6,000  | 0.95 | 5,200, 6,600, 6,400 |
| 1    | 3/3 | 1,700  | 1,300  | 0.95 | 1,500, 1,700, 2,100 |
| 3    | 3/3 | 1,000  | 100    | 0.68 | 1,000, 1,000, 1,100 |

- Train accuracy reaches 0.99 at 300-400 steps for every wd <= 1, and at 900-1,000 for wd = 3.
- wd = 0.01 seed 2 peaks at 0.986, so it did not generalize (it is not a rounding near-miss).
- wd = 0 val accuracy was still rising at the 100k cap.
- Weight norm of all parameters (starts at about 121): with wd = 0 it grows to 800-958; with
  wd = 0.01 it peaks at 700-830 and falls to 383-633; with wd >= 0.1 it only shrinks, ending
  at 26-39.

## Exp 2: training fraction x weight decay (AdamW, 3 seeds)

Median val step (censored):

| train frac | wd = 0 | wd = 0.1 | wd = 1 |
|------------|--------|----------|--------|
| 0.3 | >100k (0/3, best val 0.02) | 88,800 | 6,100 |
| 0.4 | >100k (0/3, best val 0.02-0.04) | 33,500 | 2,900 |
| 0.5 | >100k (0/3) | 20,000 | 1,700 |
| 0.6 | 45,200 | 10,600 | 1,300 |
| 0.7 | 10,800 | 5,900 | 1,000 |

Speed-up = median steps(wd = 0) / median steps(wd). `>=` = lower bound because wd = 0 is censored.

| train frac | wd = 0.1 | wd = 1 |
|------------|----------|--------|
| 0.3 | >=1.1x | >=16.4x |
| 0.4 | >=3.0x | >=34.5x |
| 0.5 | >=5.0x | >=58.8x |
| 0.6 | 4.3x | 34.8x |
| 0.7 | 1.8x | 10.8x |

## Exp 3: regularizers at 50% training data (3 seeds)

| config | reached 99% | median val step | stable | min val after | final val < 0.99 |
|--------|-------------|-----------------|--------|---------------|------------------|
| AdamW wd = 0 | 0/3 | >100k | - | - | - |
| AdamW wd = 1 | 3/3 | 1,700 | 0.95 | 0.95 | 0/3 |
| AdamW wd = 0 + dropout 0.1 | 3/3 | 4,800 | 0.98 | 0.99 | 0/3 |
| Adam + L2, lambda = 1e-4 | 3/3 | 4,500 | 0.83 | 0.01 | 2/3 (final val 0.13, 0.02) |
| Adam + L2, lambda = 1e-3 | 3/3 | 2,000 | 0.78 | 0.01 | 0/3 |
| Adam + L2, lambda = 1e-2 | 0/3 | >100k | - | - | train and val stay at chance (~0.01); weight norm ends at 0.4 |

## Instability after generalizing
Accuracy often drops sharply for one evaluation and recovers by the next (100 steps later).
After first reaching 0.99 val accuracy:
- every Adam + L2 run (lambda 1e-4 and 1e-3) falls to chance (0.01-0.03) at least once;
- AdamW wd = 1 at train fraction 0.6, seed 0, falls to 0.23; wd = 0.1 at 0.6, seed 0, to 0.18;
- 29 of the 53 runs that generalize dip below 0.95 val accuracy at least once.

Because training stops 2,000 steps after the val step, the logs cannot show whether these
spikes stop, continue, or get worse with longer training.
