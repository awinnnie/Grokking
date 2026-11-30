"""Checks for src/analysis.py on small hand-made logs (no torch needed)."""
from src.analysis import CAP, median_censored, run_metrics, speedups, summarize


def fake_log(train, val, wd=1.0, frac=0.5, seed=0, optimizer="adamw"):
    """train/val: accuracy per evaluation, logged every 100 steps."""
    hist = [{"step": 100 * i, "train_acc": t, "val_acc": v, "train_loss": 0.0, "val_loss": 0.0,
             "weight_norm": 10.0 - i}
            for i, (t, v) in enumerate(zip(train, val))]
    cfg = {"optimizer": optimizer, "wd": wd, "l2": 0.0, "dropout": 0.0, "init_scale": 1.0,
           "train_frac": frac, "seed": seed}
    return {"config": cfg, "history": hist, "name": f"fake_{wd}_{frac}_{seed}"}


def test_steps_gap_and_stability():
    log = fake_log(train=[0.1, 1.0, 1.0, 1.0, 1.0, 1.0],
                   val=[0.0, 0.1, 0.995, 0.5, 1.0, 1.0])
    m = run_metrics(log)
    assert m["train_step"] == 100
    assert m["val_step"] == 200
    assert m["gap"] == 100
    assert m["stable_frac"] == 3 / 4          # 0.995, 0.5, 1.0, 1.0 -> 3 of 4 at/above 0.99
    assert m["min_val_after"] == 0.5
    assert m["final_val"] == 1.0
    assert m["wnorm_init"] == 10.0 and m["wnorm_final"] == 5.0


def test_never_generalized_is_kept():
    m = run_metrics(fake_log(train=[1.0] * 4, val=[0.1] * 4))
    assert m["val_step"] is None and m["gap"] is None and m["stable_frac"] is None


def test_median_censored():
    assert median_censored([100, 200, 300]) == (200.0, False)
    assert median_censored([100, None, None]) == (float(CAP), True)   # 2 of 3 censored -> lower bound
    assert median_censored([100, 300, None]) == (300.0, False)        # one censored run still counts


def test_summary_and_speedup():
    logs = [fake_log([1.0] * 3, [0.0, 0.0, 1.0], wd=1.0, seed=s) for s in range(3)]   # val at 200
    logs += [fake_log([1.0] * 3, [0.0] * 3, wd=0.0, seed=s) for s in range(3)]         # never
    summ = summarize([run_metrics(l) for l in logs])
    by_wd = {s["wd"]: s for s in summ}
    assert by_wd[1.0]["n_generalized"] == 3 and by_wd[1.0]["median_val_step"] == 200
    assert by_wd[0.0]["n_generalized"] == 0 and by_wd[0.0]["median_is_lower_bound"]
    sp = speedups(summ, 1.0)
    assert len(sp) == 1 and sp[0]["ratio"] == CAP / 200 and sp[0]["is_lower_bound"]
