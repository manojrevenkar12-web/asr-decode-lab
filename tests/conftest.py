from __future__ import annotations

import os

import pytest
import torch

os.environ.setdefault("OMP_NUM_THREADS", "1")

from adl.model.net import Recogniser  # noqa: E402


@pytest.fixture()
def tiny() -> Recogniser:
    torch.manual_seed(0)
    return Recogniser(n_mels=40, d=32, heads=4, kv_heads=2, enc_layers=1, dec_layers=2, ff=64, p=0.0, max_tokens=8).eval()


@pytest.fixture(scope="session")
def fsdd() -> None:
    from adl.data.fsdd import fetch

    fetch()
