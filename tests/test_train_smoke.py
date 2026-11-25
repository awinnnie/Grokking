"""End-to-end check of model + training loop on CPU (a few seconds). Skipped if torch is missing."""
import json

import pytest

torch = pytest.importorskip("torch")

from src.model import Transformer  # noqa: E402
from src.train import default_run, run_name, train  # noqa: E402


def test_model_output_shape():
    cfg = default_run()
    model = Transformer(cfg)
    X = torch.tensor([[3, 97, 5, 98], [0, 97, 1, 98]])
    assert model(X).shape == (2, cfg["p"])


@pytest.mark.parametrize("optimizer,wd,l2", [("adamw", 1.0, 0.0), ("adam_l2", 0.0, 1e-3)])
def test_short_training_run_writes_log(tmp_path, optimizer, wd, l2):
    cfg = {**default_run(), "optimizer": optimizer, "wd": wd, "l2": l2, "max_steps": 40, "eval_every": 20}
    train(cfg, log_dir=str(tmp_path), use_wandb=False)
    log = json.loads((tmp_path / f"{run_name(cfg)}.json").read_text())
    assert [r["step"] for r in log["history"]] == [0, 20, 40]
    assert set(log["history"][0]) == {"step", "train_loss", "train_acc", "val_loss", "val_acc", "weight_norm"}
    assert log["config"]["optimizer"] == optimizer
