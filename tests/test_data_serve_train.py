import json

import numpy as np
import pytest
import torch

from adl import config
from adl.data.fsdd import trim
from adl.data.utterances import build
from adl.features import logmel
from adl.lab import report, study
from adl.serve.batcher import run_batch, simulate
from adl.train.trainer import prepare, train


def test_trim_cuts_silence() -> None:
    x = np.concatenate([np.zeros(800), np.sin(np.arange(1600) / 3.0), np.zeros(800)]).astype(np.float32)
    y = trim(x, 8000)
    assert 1500 <= len(y) <= 1800


def test_utterances_are_reproducible_and_use_the_right_takes(fsdd) -> None:
    spk = config.data()["speakers"]["train"]
    a = build(3, "t", 4, spk, "test", False)
    b = build(3, "t", 4, spk, "test", False)
    assert [u.digits for u in a] == [u.digits for u in b] and np.array_equal(a[0].wave, b[0].wave)
    assert all(3 <= len(u.digits) <= 7 for u in a)
    f = logmel(a[0].wave)
    assert f.shape[1] == 40 and abs(float(f.mean())) < 1e-3


def test_dynamic_batching_gives_batch_one_transcripts(tiny) -> None:
    torch.manual_seed(2)
    feats = [torch.randn(int(n), 40) for n in torch.randint(60, 160, (12,))]
    single = [run_batch(tiny, [f])[0] for f in feats]
    run = simulate(tiny, feats, rate=200.0, seed=0, window_ms=20, max_batch=4)
    assert run.transcripts == single
    assert max(run.batch_sizes) <= 4 and sum(run.batch_sizes) == 12
    assert min(run.latencies_ms) > 0


def test_training_resumes_to_the_same_bits(fsdd, tiny) -> None:
    cfg = dict(config.model()["train"], batch=4, warmup_steps=5)
    data = prepare(build(1, "train", 16, config.data()["speakers"]["train"], "train", True))
    state = {k: v.clone() for k, v in tiny.state_dict().items()}

    def fresh():
        tiny.load_state_dict(state)
        return tiny

    full = train(fresh(), data, cfg, 1, epochs=1)
    half = train(fresh(), data, cfg, 1, epochs=1, stop_after=2)
    done = train(fresh(), data, cfg, 1, epochs=1, resume=half)
    assert all(torch.equal(full["model"][k], done["model"][k]) for k in full["model"])


def test_heldout_refuses_to_run_twice(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    (tmp_path / study.LOCK).write_text(json.dumps({"ran": "2026-12-03"}))
    with pytest.raises(study.HeldOutLocked):
        study.run_heldout_once()


def test_report_without_results(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "REPORTS", tmp_path)
    assert "adl train" in report.markdown()
