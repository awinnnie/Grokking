# Exp 1 results: weight decay sweep on x / y mod 97

Raw numbers from `python sweep.py --summary`. No interpretation here.

## Setup
- Task: x / y mod 97 (9,312 equations), train fraction 0.5, validation = the other half
- Model: 2-layer transformer, d_model 128, 4 heads (src/model.py)
- Optimizer: AdamW, lr 1e-3, betas (0.9, 0.98), 10-step warmup, batch 512
- Seeds 0, 1, 2 (a seed sets both the split and the initialization)
- Evaluated every 100 steps; "generalized" = val accuracy first reaches 0.99
- Cap: 100,000 steps. Runs that never reach 0.99 are kept and marked "never".
- Training stops 2,000 steps after val accuracy first reaches 0.99.
- Logs: Google Drive folder `grokking_logs`, 18 json files
- W&B: awinnnie_/grokking

## Summary by weight decay (train fraction 0.5)

| wd   | generalized | median steps (runs that did) | per seed: steps (best val acc) |
|------|-------------|------------------------------|--------------------------------|
| 0.0  | 0/3 | none | s0 never (0.92), s1 never (0.67), s2 never (0.76) |
| 0.01 | 2/3 | 85,400 | s0 79,200 (0.99), s1 91,600 (0.99), s2 never (0.99) |
| 0.1  | 3/3 | 20,000 | s0 16,000, s1 20,000, s2 20,000 (all 1.00) |
| 0.3  | 3/3 | 6,400  | s0 5,200, s1 6,600, s2 6,400 (all 1.00) |
| 1.0  | 3/3 | 1,700  | s0 1,500, s1 1,700, s2 2,100 (all 1.00) |
| 3.0  | 3/3 | 1,000  | s0 1,000, s1 1,000, s2 1,100 (all 1.00) |

## Things to remember when using these numbers
- The wd=0.01 median (85,400) comes from 2 runs; the third run is censored.
- wd=0.01 seed 2: best val acc rounds to 0.99, likely just under the 0.99 threshold. Check the exact value in its json log before calling it a clear failure.
- wd=0 runs were still improving at the 100k cap (the sanity run for seed 0 ended at 0.91 val acc and rising).
- Evaluation every 100 steps limits resolution for the fastest runs (wd=3.0).
- Only train fraction 0.5 has been run so far.
