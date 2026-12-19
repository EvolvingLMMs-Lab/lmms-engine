"""Unit test for the shared Muon parameter grouping (requires triton).

Run standalone:  PYTHONPATH=src python test/train/test_muon.py
"""

import os
import sys

sys.path.insert(0, os.environ.get("PROJECT_ROOT", os.path.join(os.path.dirname(__file__), "..", "..", "src")))


def main() -> bool:
    try:
        import triton  # noqa: F401

        from lmms_engine.utils.muon_utils import build_muon_param_groups
    except ImportError as e:
        # triton (and thus the Muon optimizer module) is GPU-only; skip on
        # CPU-only environments.
        print(f"SKIP (no triton on this host): {e}")
        return True

    import torch

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = torch.nn.Embedding(16, 8)
            self.proj = torch.nn.Linear(8, 8)
            self.norm = torch.nn.LayerNorm(8)
            self.frozen = torch.nn.Linear(8, 8)
            for p in self.frozen.parameters():
                p.requires_grad_(False)

    model = Tiny()
    groups = build_muon_param_groups(model, learning_rate=1e-4, weight_decay=0.1)
    muon_params = [p for g in groups if g["use_muon"] for p in g["params"]]
    adam_params = [p for g in groups if not g["use_muon"] for p in g["params"]]
    n_muon, n_adam = len(muon_params), len(adam_params)
    if n_muon != 1 or n_adam != 4:  # proj.weight -> muon; emb.weight, norm.weight, norm.bias, proj.bias -> adam
        print(f"FAIL unexpected muon/adam split: muon={n_muon} adam={n_adam}")
        return False

    # weight-decay routing: matrices decay, norms/biases do not
    by_id = {id(p): (g["use_muon"], g["weight_decay"]) for g in groups for p in g["params"]}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        use_muon, wd = by_id[id(p)]
        if "norm" in name or name.endswith("bias"):
            if wd != 0.0:
                print(f"FAIL {name} should not be decayed, got weight_decay={wd}")
                return False
        if use_muon and p.ndim != 2:
            print(f"FAIL {name} is {p.ndim}D but routed to muon")
            return False

    print("PASS muon param grouping")
    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
