from pathlib import Path

import numpy as np
import pybamm
import pytest

from calibration.sbi_0p1c_region_exploration import backbone_profiles, rank_backbones, explore_regions
from calibration.sbi_0p1c_observation import load_config
from configs.cell_specs import lg_mj1_spec as spec


ROOT = Path(__file__).resolve().parents[1]
CONFIG = load_config(ROOT / "configs/sbi_0p1c_physical_prior.json")


def coordinates():
    return np.array([[-13, -13, -5, -5, 1, 1, -3, .6, .6, .7, .2]])


def test_backbone_has_exact_uniform_inventory_balance_and_no_time_axis():
    q = np.array([0, .5, 1.0])
    z = coordinates()
    result = backbone_profiles(q, z, CONFIG)
    faraday = float(pybamm.constants.F.evaluate())
    n_full = spec.AREA * spec.L_N * spec.CS_MAX_N * .6 * faraday / 3600
    p_full = spec.AREA * spec.L_P * spec.CS_MAX_P * .6 * faraday / 3600
    np.testing.assert_allclose((.7 - result["theta_n"])[0] * n_full, q, atol=1e-14)
    np.testing.assert_allclose((result["theta_p"] - .2)[0] * p_full, q, atol=1e-14)
    expected = float((spec.cathode_ocp_mj1(.2) - spec.anode_ocp_mj1(.7)).evaluate())
    assert result["voltage_v"][0, 0] == expected
    assert result["full_capacity_supported"].tolist() == [True]
    assert "time_s" not in result


def test_transport_parameters_are_omitted_from_backbone_not_estimated_or_frozen():
    z = np.tile(coordinates(), (2, 1))
    z[1, :7] = [-10, -16, -2, -8, 6, .3, -5]
    before = z.copy()
    result = backbone_profiles([0, 1, 2], z, CONFIG)
    assert np.array_equal(result["voltage_v"][0], result["voltage_v"][1])
    assert np.array_equal(z, before)


def test_invalid_sto_is_reported_without_clipping_capacity_or_filling_voltage():
    result = backbone_profiles([0, 2.5, 3.5], coordinates(), CONFIG)
    assert result["full_capacity_supported"].tolist() == [False]
    assert result["theta_n"][0, -1] < 0
    assert result["valid_sto"][0, -1] == False
    assert np.isnan(result["voltage_v"][0, -1])
    assert result["voltage_v"].shape == (1, 3)


def test_positive_vacancy_exhaustion_is_independently_detected():
    z = coordinates()
    z[0, 7:] = [.73, .4, .873, .3]
    result = backbone_profiles([0, 2.4], z, CONFIG)
    assert result["theta_p"][0, -1] > 1
    assert result["theta_n"][0, -1] > 0
    assert np.isnan(result["voltage_v"][0, -1])


@pytest.mark.parametrize("q", [[-1, 0], [0, np.nan], [[0, 1]], [0, 1, 1]])
def test_invalid_capacity_axis_is_rejected(q):
    with pytest.raises(ValueError, match="capacity"):
        backbone_profiles(q, coordinates(), CONFIG)


def test_joint_domain_is_checked_before_exploration():
    z = coordinates()
    z[0, 10] = 0
    with pytest.raises(ValueError, match="joint prior"):
        backbone_profiles([0, 1], z, CONFIG)


def test_ranking_recovers_known_synthetic_backbone_without_partial_curve_scoring():
    q = np.linspace(0, 2.9, 100)
    z = np.tile(coordinates(), (3, 1))
    z[1, 8] = .62
    z[2, 7] = .4  # Insufficient negative inventory for the full source capacity.
    observed = backbone_profiles(q, z[:1], CONFIG)["voltage_v"][0]
    result = rank_backbones(q, observed, z, CONFIG)
    assert result["ranking"].tolist() == [0, 1, 2]
    assert result["voltage_rmse_v"][0] == 0
    assert result["voltage_rmse_v"][1] > 0
    assert np.isinf(result["voltage_rmse_v"][2])
    assert result["full_capacity_supported"].tolist() == [True, True, False]


def test_ranking_preserves_voltage_residual_without_a_free_offset_or_clipping():
    q = np.linspace(0, 2.9, 100)
    z = coordinates()
    observed = backbone_profiles(q, z, CONFIG)["voltage_v"][0] + .002
    before = observed.copy()
    result = rank_backbones(q, observed, z, CONFIG)
    assert result["voltage_rmse_v"][0] == pytest.approx(.002, abs=1e-14)
    assert np.array_equal(observed, before)


@pytest.fixture
def registered_curves(tmp_path):
    import json
    import pandas as pd
    from calibration.sbi_0p1c_observation import sha256
    from calibration.sbi_0p1c_observation import encode_qv

    root = tmp_path / "observations"
    root.mkdir()
    records = []
    for cell, capacity in [(1, 2.5), (2, 2.9), (3, 3.1)]:
        relative = Path(f"cell_{cell}/rpt_100")
        directory = root / relative
        directory.mkdir(parents=True)
        path = directory / "observation_qv.npy"
        np.save(path, encode_qv([0, capacity], [4.2, 2.5], CONFIG))
        metadata = {"cell_id": cell, "nominal_checkpoint_cycles": 100,
                    "source_member": f"D/D_{cell}.csv", "source_sha256": "synthetic_fixture",
                    "quality_notes": [], "status": "encoded_not_inferred",
                    "endpoint_capacity_ah": capacity, "endpoint_voltage_v": 2.5,
                    "time_reconstructed": False, "experimental_noise_added": False,
                    "observation_sha256": sha256(path)}
        (directory / "report.json").write_text(json.dumps(metadata))
        records.append({"cell_id": cell, "nominal_checkpoint_cycles": 100,
                        "status": "encoded_not_inferred", "report": str(relative / "report.json")})
    pd.DataFrame(records).to_csv(root / "records.csv", index=False)
    (root / "manifest.json").write_text(json.dumps({"record_count": 3, "encoded_count": 3,
                                                  "dataset_role": "Joule-adapted"}))
    return root


def test_exploration_publishes_reproducible_pool_and_actual_representatives(registered_curves, tmp_path):
    import json
    import pandas as pd

    output = tmp_path / "run"
    report = explore_regions(ROOT / "configs/sbi_0p1c_physical_prior.json", registered_curves,
                             output, count=32, seed=1, max_proposals=4096)
    assert report["new_forward_count"] == 0
    assert report["posterior_generated"] is False
    assert report["backbone_is_complete_cccv"] is False
    assert report["prior_changed"] is False
    assert [r["cell_id"] for r in report["representatives"]] == [1, 2, 3]
    pool = np.load(output / "regions/pool_coordinates_11.npy")
    assert pool.shape == (32, 11)
    candidates = pd.read_csv(output / "regions/ranked_candidates.csv")
    assert set(candidates.target) == {"minimum", "median", "maximum"}
    for row in candidates.itertuples():
        assert row.voltage_rmse_v >= 0
        assert pool[row.pool_id, 7] == pytest.approx(row.eps_s_n)
    with pytest.raises(FileExistsError, match="overwrite"):
        explore_regions(ROOT / "configs/sbi_0p1c_physical_prior.json", registered_curves,
                        output, count=32, seed=1, max_proposals=4096)
    assert np.array_equal(pool, np.load(output / "regions/pool_coordinates_11.npy"))


def test_exploration_rejects_changed_source_array_without_half_output(registered_curves, tmp_path):
    (registered_curves / "cell_1/rpt_100/observation_qv.npy").write_bytes(b"changed")
    output = tmp_path / "run"
    with pytest.raises(ValueError, match="observation.*changed"):
        explore_regions(ROOT / "configs/sbi_0p1c_physical_prior.json", registered_curves,
                        output, count=32, seed=1, max_proposals=4096)
    assert not (output / "regions").exists()
    assert not list(output.glob(".*staging*"))
