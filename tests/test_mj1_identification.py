import numpy as np
import pandas as pd
import pytest

import calibration.mj1_identification as identification


def inputs(monkeypatch):
    records = pd.DataFrame(
        dict(
            measurement_id=[2, 1],
            source_row_start=[20, 0],
            source_row_end=[30, 10],
            sbi_status=["training_protocol_unverified"] * 2,
        )
    )
    meta = dict(
        cell_id=78,
        protocol=dict(ambient_temperature_k=298.15),
        preprocessing=dict(source_sha256="a" * 64),
    )
    curves = {
        mid: pd.DataFrame(
            dict(
                measurement_id=[mid] * 11,
                source_row=np.arange(start, start + 11),
                time_s=np.linspace(0, 3600, 11),
                voltage_v=np.linspace(4.2, 2.5, 11),
                current_a=[-3.5] * 11,
            )
        )
        for mid, start in [(1, 0), (2, 20)]
    }
    monkeypatch.setattr(
        identification, "read_cell", lambda path: ({"sbi": records}, meta)
    )
    monkeypatch.setattr(
        identification,
        "measurement_curves",
        lambda path, ids: {mid: curves[mid] for mid in ids},
    )
    return records, meta, curves


def test_canonical_binding_keeps_blind_independent_and_sampling_blocked(
    monkeypatch, tmp_path
):
    inputs(monkeypatch)
    prepared = identification.prepare_input(
        tmp_path,
        dict(
            rate_contract=dict(
                validated_c_rates=[], training_protocol_status="unverified"
            )
        ),
    )
    assert (
        prepared.inference.shape == (1, 100) and prepared.inference.dtype == np.float32
    )
    assert prepared.blind.shape == (1, 100)
    assert prepared.report["inference"]["measurement_id"] == 1
    assert prepared.report["blind"]["measurement_id"] == 2
    assert prepared.report["posterior_ready"] is False
    assert prepared.report["blind_used_for_conditioning"] is False
    assert "training_protocol_unverified" in prepared.report["sampling_blockers"]


@pytest.mark.parametrize(
    "problem", ["overlap", "internal_pulse", "time_reset", "source_gap", "dynamic_rate"]
)
def test_bad_input_is_rejected_without_loading_a_model(monkeypatch, tmp_path, problem):
    r, m, c = inputs(monkeypatch)
    if problem == "overlap":
        r.loc[r.measurement_id.eq(2), ["source_row_start", "source_row_end"]] = [10, 20]
    if problem == "internal_pulse":
        c[1].loc[5, "current_a"] = 0
    if problem == "time_reset":
        c[1].loc[5, "time_s"] = 0
    if problem == "source_gap":
        c[1].loc[5, "source_row"] = 99
    if problem == "dynamic_rate":
        c[1].loc[5, "current_a"] = -7
    with pytest.raises(ValueError):
        identification.prepare_input(tmp_path, {})


def test_fifty_thousand_contract_never_clips_samples():
    s = np.full((50000, 11), 0.5, dtype=np.float32)
    before = s.copy()
    report = identification.posterior_statistics(s, np.zeros(11), np.ones(11))
    assert report["sample_count"] == 50000
    np.testing.assert_array_equal(s, before)
    s[0, 0] = 1.1
    with pytest.raises(ValueError, match="prior support"):
        identification.posterior_statistics(s, np.zeros(11), np.ones(11))
    assert s[0, 0] > 1


def test_wrong_shape_and_nonfinite_posterior_rejected():
    for s in [np.zeros((10, 11)), np.full((50000, 11), np.nan)]:
        with pytest.raises(ValueError):
            identification.posterior_statistics(s, np.zeros(11), np.ones(11))
