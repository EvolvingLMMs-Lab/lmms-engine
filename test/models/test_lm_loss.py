import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

# As in test_wan_video_scheduler, avoid importing the optional model backends.
_LOSS_PATH = Path(__file__).resolve().parents[2] / "src" / "lmms_engine" / "models" / "common_ops" / "loss.py"
_spec = importlib.util.spec_from_file_location("lm_loss_under_test", _LOSS_PATH)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)


@pytest.mark.parametrize("count", [None, 4, torch.tensor(4)])
def test_loss_reduction_with_optional_batch_count(count):
    hidden = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 2.0], [1.0, 1.0]]])
    labels = torch.tensor([[-100, 0, -100, 1]])
    weight = torch.eye(2)
    loss = _module.compute_lm_loss(hidden, labels, weight, 2, loss_fn="ce", kwargs={"num_items_in_batch": count})

    # Two supervised tokens in this microbatch, possibly part of a larger accumulation window.
    total = torch.nn.functional.cross_entropy(hidden[0, [0, 2]], torch.tensor([0, 1]), reduction="sum")
    torch.testing.assert_close(loss, total / (2 if count is None else 4))
