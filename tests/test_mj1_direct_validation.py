import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from calibration import mj1_direct_validation as validation


def test_nominal_one_c_input_and_duplicate_rejection():
    c = pd.DataFrame(
        dict(
            time_s=[10.0, 1810.0, 3610.0],
            voltage_v=[4.2, 3.5, 2.5],
            current_a=[-3.499] * 3,
            source_row=[1, 2, 3],
            measurement_id=[11] * 3,
        )
    )
    r = SimpleNamespace(source_row_start=1, source_row_end=3, measurement_id=11)
    obs, info = validation.one_c_observation(c, r)
    assert obs.shape == (1, 100) and obs.dtype == np.float32
    assert obs[0, -1] == 1.0
    assert info["normalization_current_a"] == 3.5
    assert info["current_a"] == -3.499
    c.loc[1, "time_s"] = 10.0
    with pytest.raises(ValueError, match="strictly increasing"):
        validation.one_c_observation(c, r)
    c["time_s"] = [10.0, 1810.0, 3610.0]
    c["current_a"] = -0.175
    with pytest.raises(ValueError, match="1C"):
        validation.one_c_observation(c, r)


def test_counter_preserves_draws_and_counts_overshoot():
    flow = SimpleNamespace(
        sample=lambda n, **kw: np.arange(n * 11).reshape(n, 11) / 100.0
    )
    original = flow.sample
    stats = []
    check = lambda x: np.all(x < 0.5, axis=1)
    with validation.count_proposals(flow, check, stats.append, limit=20) as counter:
        expected = original(10)
        np.testing.assert_array_equal(flow.sample(10), expected)
        assert counter["candidates"] == 10
        assert counter["in_support"] == int(check(expected).sum())
    assert flow.sample is original


def test_zero_acceptance_candidate_budget_stops_before_extra_draw():
    calls = []
    flow = SimpleNamespace(sample=lambda n, **kw: calls.append(n) or np.zeros((n, 11)))
    with validation.count_proposals(
        flow, lambda x: np.zeros(len(x), bool), lambda s: None, limit=10
    ):
        flow.sample(6)
        with pytest.raises(validation.CandidateBudgetExceeded):
            flow.sample(6)
    assert calls == [6]


def test_nonfinite_candidates_are_not_silently_rejected():
    flow = SimpleNamespace(sample=lambda n, **kw: np.full((n, 11), np.nan))
    snapshots = []
    with validation.count_proposals(
        flow, lambda x: np.zeros(len(x), bool), snapshots.append
    ):
        with pytest.raises(ValueError, match="nonfinite"):
            flow.sample(3)
    assert snapshots[-1]["nonfinite_candidates"] == 3


def test_seed_watchdog_kills_only_owned_process_and_no_success(tmp_path):
    result = validation.supervise(
        [sys.executable, "-c", "import time; time.sleep(10)"], tmp_path, timeout=0.05
    )
    assert result["status"] == "timeout"
    assert result["candidates"] is None
    assert not (tmp_path / "samples.npy").exists()


def test_failure_preserves_traceback_not_success(tmp_path):
    result = validation.supervise(
        [sys.executable, "-c", 'raise RuntimeError("deliberate failure")'],
        tmp_path,
        timeout=5,
    )
    assert result["status"] == "error"
    assert "deliberate failure" in (tmp_path / "worker.log").read_text()


def test_diagnostic_samples_cannot_be_padded_or_clipped():
    samples = np.full((512, 11), 0.5)
    info = validation.sample_statistics(samples, np.zeros(11), np.ones(11))
    assert info["sample_count"] == 512
    samples[0, 0] = 2
    with pytest.raises(ValueError, match="support"):
        validation.sample_statistics(samples, np.zeros(11), np.ones(11))
    assert samples[0, 0] == 2


def test_actual_native_directposterior_counter_parity():
    """Use installed legacy SBI with a tiny fake density, never the real model."""
    from pathlib import Path

    native = Path(".venv-sbi-legacy/bin/python").resolve()
    if not native.exists():
        pytest.skip("native environment not installed")
    code = """
import numpy as np, torch
from torch import nn
from sbi.inference.posteriors.direct_posterior import DirectPosterior
from sbi.utils import BoxUniform, within_support
from calibration.mj1_direct_validation import count_proposals
class Flow(nn.Module):
 def __init__(self):
  super().__init__(); self.anchor=nn.Parameter(torch.tensor(0.))
 def sample(self,n,context=None): return torch.rand((1,n,11)) * 1.2
 def log_prob(self,x,context=None): return x.sum(-1)*0
prior=BoxUniform(torch.zeros(11),torch.ones(11))
flow=Flow(); posterior=DirectPosterior(flow,prior,x_shape=torch.Size([1,100]))
x=torch.ones(1,100)
torch.manual_seed(0); expected=posterior.sample((32,),x=x,show_progress_bars=False)
torch.manual_seed(0)
with count_proposals(flow,lambda t: within_support(prior,t),lambda s:None) as c:
 actual=posterior.sample((32,),x=x,show_progress_bars=False)
assert torch.equal(actual,expected)
assert c['in_support'] >= 32 and c['candidates'] >= c['in_support']
print('native parity passed')
"""
    proc = subprocess.run(
        [str(native), "-c", code], text=True, capture_output=True, timeout=30
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
