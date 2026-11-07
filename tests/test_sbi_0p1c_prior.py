import copy
import json
from pathlib import Path

import numpy as np
import pybamm
import pytest

from calibration.sbi_0p1c_observation import load_config
from calibration.sbi_0p1c_prior import decode_parameters, domain_diagnostics, sample_prior
from configs.cell_specs.lg_mj1_spec import anode_ocp_mj1, cathode_ocp_mj1


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs/sbi_0p1c_prior.json"


def center(config):
    return np.array([(p["low"] + p["high"]) / 2 for p in config["prior"]["parameters"]])


def test_versioned_prior_preserves_author_coordinates_and_has_no_compute_authorization():
    config = load_config(CONFIG_PATH)
    assert config["prior"]["kind"] == "joint_uniform_conditioned_author_box"
    assert config["prior"]["version"] == 1
    assert config["prior"]["parameters"][7]["high"] == 0.73
    assert config["prior"]["parameters"][8]["high"] == 0.64
    assert config["prior"]["parameters"][10]["low"] == 0
    assert config["compute_budget"]["approved"] is False
    assert "source_path" not in config["prior"]


def test_domain_records_box_geometry_ocv_and_nonfinite_reasons_without_clipping():
    config = load_config(CONFIG_PATH)
    points = np.tile(center(config), (5, 1))
    points[1, 7] = 0.74
    points[2, 10] = 0
    points[3, 9] = np.nan
    points[4, 0] = -17
    before = points.copy()
    result = domain_diagnostics(points, config)
    assert result["valid"].tolist() == [True, False, False, False, False]
    assert result["outside_box"].tolist() == [False, True, False, False, True]
    assert result["outside_geometry"].tolist() == [False, True, False, False, False]
    assert result["outside_ocv"][2]
    assert result["nonfinite"][3]
    assert np.array_equal(points, before, equal_nan=True)
    expected = float((cathode_ocp_mj1(points[0, 10]) - anode_ocp_mj1(points[0, 9])).evaluate())
    assert result["ocv_v"][0] == expected


def test_decode_rejects_joint_ocv_violations_but_keeps_historical_box_behavior():
    physical = load_config(CONFIG_PATH)
    values = center(physical)
    values[10] = 0
    with pytest.raises(ValueError, match="OCV"):
        decode_parameters(values, physical)
    legacy = load_config(ROOT / "configs/internal/sbi_0p1c.json")
    assert decode_parameters(values, legacy)[10] == 0
    values[10] = 0.3
    decoded = decode_parameters(values, physical)
    assert decoded[0] == pytest.approx(1e-13)
    assert np.array_equal(decoded[7:], values[7:])


def test_joint_rejection_is_exactly_the_accepted_prefix_of_uniform_proposals():
    config = load_config(CONFIG_PATH)
    parameters = config["prior"]["parameters"]
    low = np.array([p["low"] for p in parameters])
    high = np.array([p["high"] for p in parameters])
    proposals = np.random.default_rng(23).uniform(low, high, (4096, 11))
    ocv = (cathode_ocp_mj1(pybamm.Array(proposals[:, 10]))
           - anode_ocp_mj1(pybamm.Array(proposals[:, 9]))).evaluate().ravel()
    accepted = proposals[(ocv >= 2.5) & (ocv <= 4.2)]
    samples, report = sample_prior(config, 64, seed=23, max_proposals=4096)
    assert np.array_equal(samples, accepted[:64])
    assert np.array_equal(samples, sample_prior(config, 64, seed=23, max_proposals=4096)[0])
    assert not np.array_equal(samples, sample_prior(config, 64, seed=24, max_proposals=4096)[0])
    assert report["rejected_ocv"] == 4096 - len(accepted)
    assert report["proposals_drawn"] == 4096
    assert report["solver_success_conditioned"] is False
    rng = np.random.default_rng(23)
    assert np.array_equal(samples, sample_prior(config, 64, rng=rng, max_proposals=4096)[0])


def test_theta_marginal_matches_joint_area_instead_of_uniform_negative_theta():
    config = load_config(CONFIG_PATH)
    samples, _ = sample_prior(config, 20000, seed=12, max_proposals=100000)
    n = np.linspace(0.473, 0.873, 1001)
    p = np.linspace(0, 0.3755, 1001)
    ocv = (cathode_ocp_mj1(pybamm.Array(p)).evaluate().ravel()[None, :]
           - anode_ocp_mj1(pybamm.Array(n)).evaluate().ravel()[:, None])
    weights = ((ocv >= 2.5) & (ocv <= 4.2)).mean(axis=1)
    reference_mean = np.sum(n * weights) / np.sum(weights)
    assert samples[:, 9].mean() == pytest.approx(reference_mean, abs=0.002)
    # A theta_n-first conditional draw has the wrong uniform marginal.
    assert abs(reference_mean - n.mean()) > 0.001
    assert np.all(domain_diagnostics(samples, config)["valid"])
    assert samples[:, 7].mean() == pytest.approx(0.565, abs=0.003)


def test_bounded_sampler_fails_explicitly_and_never_changes_the_prior():
    config = load_config(CONFIG_PATH)
    before = copy.deepcopy(config)
    with pytest.raises(ValueError, match="proposal budget exhausted"):
        sample_prior(config, 64, seed=0, max_proposals=64)
    assert config == before
    with pytest.raises(ValueError, match="positive integer"):
        sample_prior(config, 0, seed=0)
    with pytest.raises(ValueError, match="seed or rng"):
        sample_prior(config, 2, seed=0, rng=np.random.default_rng(0))


@pytest.mark.parametrize("voltage,valid", [(2.5, True), (4.2, True),
                                           (np.nextafter(2.5, -np.inf), False),
                                           (np.nextafter(4.2, np.inf), False)])
def test_closed_ocv_boundary_has_no_hidden_tolerance_or_clipping(monkeypatch, voltage, valid):
    from configs.cell_specs import lg_mj1_spec

    config = load_config(CONFIG_PATH)
    monkeypatch.setattr(lg_mj1_spec, "cathode_ocp_mj1", lambda sto: sto * 0 + voltage)
    monkeypatch.setattr(lg_mj1_spec, "anode_ocp_mj1", lambda sto: sto * 0)
    assert bool(domain_diagnostics(center(config)[None, :], config)["valid"][0]) is valid


@pytest.mark.parametrize("change", ["unknown_kind", "wrong_version", "theta_lower", "changed_ocv",
                                    "changed_temperature", "changed_initial_state", "changed_observation"])
def test_load_rejects_silent_physical_prior_semantic_changes(tmp_path, change):
    config = json.loads(CONFIG_PATH.read_text())
    if change == "unknown_kind":
        config["prior"]["kind"] = "uniform_theta_n_then_conditional_theta_p"
    elif change == "wrong_version":
        config["prior"]["version"] = 2
    elif change == "theta_lower":
        config["prior"]["parameters"][10]["low"] = 0.193
    elif change == "changed_ocv":
        config["prior"]["ocv_bounds_v"] = [2.5, 4.21]
    elif change == "changed_temperature":
        config["protocol"]["temperature_k"] = 303.15
    elif change == "changed_initial_state":
        config["initial_state"]["electrolyte_concentration_mol_m3"] = 1000
    else:
        config["observation"]["points"] = 101
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="prior|contract"):
        load_config(path)
