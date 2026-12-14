from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest

from cccv_simulation import round5_hd_contrast as hd


def _cycle(q_total: float, *, q_cc: float | None = None, q_cv: float | None = None, plated: float = 0.01) -> dict:
    cc = q_total * 0.9 if q_cc is None else q_cc
    cv = q_total - cc if q_cv is None else q_cv
    return {
        "q_cc_ah": cc,
        "q_cv_ah": cv,
        "q_total_ah": q_total,
        "plated_li_mol_end": plated,
    }


def _arm(*, j_mAh: float, probe_ah: float, plated_end: float) -> dict:
    pre = _cycle(3.0, plated=0.012)
    post = [
        _cycle(3.0 + j_mAh / 1000.0 - index * 0.0001, plated=plated_end)
        for index in range(20)
    ]
    return {
        "pre_cycle": pre,
        "post_cycles": post,
        "probe": {"q_total_ah": probe_ah, "state_identity_unchanged": True},
        "treatment": {"end_plated_li_mol": plated_end},
        "conservation_gates": [hd.conservation_gate(0.0, 0.0)],
    }


def _four_arm_fixture(*, j_by_arm: dict[str, float] | None = None, probe_by_arm: dict[str, float] | None = None) -> tuple[dict, dict]:
    j_by_arm = j_by_arm or {"H_rpt": 20.0, "H_sham": 5.0, "D_rpt": 8.0, "D_sham": 4.0}
    probe_by_arm = probe_by_arm or {"H_rpt": 3.020, "H_sham": 3.012, "D_rpt": 3.005, "D_sham": 3.003}
    plated = {"H_rpt": 0.010, "H_sham": 0.011, "D_rpt": 0.009, "D_sham": 0.010}
    arms = {
        label: _arm(j_mAh=j_by_arm[label], probe_ah=probe_by_arm[label], plated_end=plated[label])
        for label in hd.EXPECTED_ARM_LABELS
    }
    shams = {
        "H_sham": {"status": "completed", "time_residual_s": 0.0, "neg_sto_residual": 0.0},
        "D_sham": {"status": "completed", "time_residual_s": 0.0005, "neg_sto_residual": -1e-6},
    }
    return arms, shams


def test_extract_cc_cv_discharge_reports_components_and_duration():
    rows = [
        {"phase": "CC1", "event_completed": True, "discharge_capacity_change_ah": 0.0, "start_time_s": 0.0, "end_time_s": 10.0},
        {"phase": "discharge_CC", "event_completed": True, "discharge_capacity_change_ah": 2.4, "start_time_s": 10.0, "end_time_s": 3610.0},
        {"phase": "discharge_CV", "event_completed": True, "discharge_capacity_change_ah": 0.3, "start_time_s": 3610.0, "end_time_s": 4210.0},
    ]
    result = hd.extract_cc_cv_discharge(rows)
    assert result["q_cc_ah"] == pytest.approx(2.4)
    assert result["q_cv_ah"] == pytest.approx(0.3)
    assert result["q_total_ah"] == pytest.approx(2.7)
    assert result["duration_s"] == pytest.approx(4210.0)
    rows[1]["event_completed"] = False
    with pytest.raises(ValueError, match="did not complete"):
        hd.extract_cc_cv_discharge(rows)


def test_four_arm_interaction_and_inventory_component_threshold():
    arms, shams = _four_arm_fixture()
    result = hd.evaluate_four_arm_contrast(arms, shams=shams)
    assert result["status"] == "completed"
    assert result["interaction"]["dd_J_total_mAh"] == pytest.approx(11.0)
    assert result["interaction"]["dd_0p1c_probe_mAh"] == pytest.approx(6.0)
    assert result["native_model_explains_hd_gap"] is True
    assert result["dominant_component"] == "0p1c_inventory"
    assert result["verdict_scope"] == "controlled_unified_D_post_treatment_rpt_interaction_only"
    assert result["arms"]["H_rpt"]["Q1_minus_Q10_total_mAh"] == pytest.approx(0.9)


def test_four_arm_threshold_is_inclusive_and_cv_cc_interaction_is_reported():
    arms, shams = _four_arm_fixture(
        j_by_arm={"H_rpt": 12.0, "H_sham": 5.0, "D_rpt": 10.0, "D_sham": 8.4605},
        probe_by_arm={"H_rpt": 3.020, "H_sham": 3.014, "D_rpt": 3.005, "D_sham": 3.003},
    )
    result = hd.evaluate_four_arm_contrast(arms, shams=shams)
    assert result["interaction"]["dd_J_total_mAh"] == pytest.approx(5.4605)
    assert result["native_model_explains_hd_gap"] is True
    assert result["dominant_component"] == "0p1c_inventory"
    assert result["interaction"]["dd_J_cc_mAh"] == pytest.approx(5.4605 * 0.9)
    assert result["interaction"]["dd_J_cv_mAh"] == pytest.approx(5.4605 * 0.1)


def test_report_renders_exact_four_arm_metrics_and_verdict():
    arms, shams = _four_arm_fixture()
    for arm in arms.values():
        arm["treatment"]["delta_plated_li_mAh_equivalent"] = 0.25
        arm["max_abs_lithium_residual_mol"] = 0.0
        arm["max_abs_pore_residual_m3"] = 0.0
    verdict = hd.evaluate_four_arm_contrast(arms, shams=shams)
    report = hd.render_report({
        "verdict": verdict,
        "arms": arms,
        "created_at_utc": "test",
        "git_commit_sha": "test",
        "slurm_job_id": "test",
    })
    assert "H_rpt" in report and "H_sham" in report and "D_rpt" in report and "D_sham" in report
    assert "dd_J_total_mAh" in report
    assert "native_model_explains_hd_gap" in report
    assert "max Li 残差" in report


@pytest.mark.parametrize(
    "change,reason_fragment",
    [
        ("time", "time_residual_exceeds"),
        ("sto", "neg_sto_residual_exceeds"),
        ("conservation", "conservation_gates_failed"),
        ("probe", "probes_mutated_state"),
    ],
)
def test_indeterminate_gates_withhold_scoped_verdict(change: str, reason_fragment: str):
    arms, shams = _four_arm_fixture()
    if change == "time":
        shams["H_sham"]["time_residual_s"] = 0.00101
    elif change == "sto":
        shams["D_sham"]["neg_sto_residual"] = 1.0001e-5
    elif change == "conservation":
        arms["D_rpt"]["conservation_gates"] = [hd.conservation_gate(1e-12, 0.0)]
    else:
        arms["H_sham"]["probe"]["state_identity_unchanged"] = False
    result = hd.evaluate_four_arm_contrast(arms, shams=shams)
    assert result["status"] == "indeterminate"
    assert result["native_model_explains_hd_gap"] is None
    assert result["dominant_component"] == "indeterminate"
    assert any(reason_fragment in reason for reason in result["indeterminate_reasons"])


def test_sham_calibration_compensates_stripping_then_uses_secant():
    seen = []
    residuals = []

    def evaluate(iteration: int, trim_li_mol: float) -> dict:
        seen.append((iteration, trim_li_mol))
        residual = trim_li_mol - 0.3
        residuals.append(residual)
        return {
            "time_residual_s": 0.0,
            "neg_sto_residual": residual,
            "actual_rest_delta_plated_li_mol": -0.2,
        }

    result = hd.calibrate_sham_trim(gross_trim_li_mol=0.7, evaluator=evaluate)
    assert result["status"] == "completed"
    assert result["selected_iteration"] == 2
    assert [row[0] for row in seen] == [0, 1, 2]
    assert [row[1] for row in seen] == pytest.approx([0.7, 0.5, 0.3])
    assert residuals[0] > residuals[1] > 0.0
    assert residuals[2] == pytest.approx(0.0)


def _install_fake_sham_execution(monkeypatch, *, start_neg: float, target_neg: float,
                                 stripping_delta: float, sto_per_trim: float):
    calls = []

    class FakeEngine:
        def __init__(self):
            self.state = object()
            self.neg_sto = start_neg
            self.plated_li_mol = 0.02
            self.target_neg_sto = target_neg
            self._counterfactual_action_history = []

    base_engine = FakeEngine()
    monkeypatch.setattr(hd, "_branch_copy", lambda _engine: FakeEngine())
    monkeypatch.setattr(
        hd,
        "_record_end_inventory",
        lambda engine: {
            "neg_sto_end": engine.neg_sto,
            "plated_li_mol_end": engine.plated_li_mol,
        },
    )
    monkeypatch.setattr(hd, "_last_scalar", lambda _solution, _name: start_neg)

    def run_specs(engine, *, specs, **_kwargs):
        spec = specs[0]
        duration = float(spec["duration_s"])
        calls.append((spec["control"], spec.get("direction"), duration))
        if spec["control"] == "REST":
            engine.neg_sto = engine.target_neg_sto
            engine.plated_li_mol += stripping_delta
        else:
            trim_li_mol = duration * float(spec["nominal_current_a"]) / hd.FARADAY_C_PER_MOL
            if spec["direction"] == "discharge":
                trim_li_mol = -trim_li_mol
            engine.neg_sto += trim_li_mol * sto_per_trim
        return {"duration_s": duration, "conservation_gate": hd.conservation_gate(0.0, 0.0)}

    monkeypatch.setattr(hd, "_run_specs_on_engine", run_specs)
    return base_engine, calls


def test_zero_gross_trim_runs_a_pure_rest_trial_and_passes_match_gates(monkeypatch):
    base_engine, calls = _install_fake_sham_execution(
        monkeypatch,
        start_neg=0.7,
        target_neg=0.7,
        stripping_delta=-0.1,
        sto_per_trim=1.0,
    )

    result = hd._calibrate_branch_sham(
        base_engine,
        code="D",
        arm_label="D_sham_zero_gross",
        rpt={"duration_s": 600.0, "b37_end_state": {"neg_sto_end": 0.7}},
    )

    assert result["summary"]["status"] == "completed"
    assert result["summary"]["candidate_trim_li_mol"] == 0.0
    assert result["summary"]["trim_direction"] == "none"
    assert result["summary"]["trim_duration_s"] == 0.0
    assert result["summary"]["match_gate"]["passed"] is True
    assert result["summary"]["conservation_gates"] == [hd.conservation_gate(0.0, 0.0)]
    assert [call[0] for call in calls] == ["REST"]


def test_exact_zero_secant_root_runs_a_pure_rest_trial_and_passes_match_gates(monkeypatch):
    gross = 1.0 / 16384.0
    base_engine, calls = _install_fake_sham_execution(
        monkeypatch,
        start_neg=0.5,
        target_neg=0.5 + gross,
        stripping_delta=-(gross / 2.0),
        sto_per_trim=1.0,
    )

    result = hd._calibrate_branch_sham(
        base_engine,
        code="D",
        arm_label="D_sham_zero_secant",
        rpt={"duration_s": 600.0, "b37_end_state": {"neg_sto_end": 0.5 + gross}},
    )

    iterations = result["summary"]["calibration_iterations"]
    assert [row["candidate_trim_li_mol"] for row in iterations] == pytest.approx([gross, gross / 2.0, 0.0])
    assert iterations[2]["candidate_trim_li_mol"] == 0.0
    assert iterations[2]["trim_direction"] == "none"
    assert iterations[2]["trim_duration_s"] == 0.0
    assert iterations[2]["match_gate"]["passed"] is True
    assert all(gate["passed"] is True for gate in iterations[2]["conservation_gates"])
    assert [call[0] for call in calls] == ["REST", "CC", "REST", "CC", "REST"]


def test_sham_calibration_fails_closed_after_three_unmatched_iterations():
    result = hd.calibrate_sham_trim(
        gross_trim_li_mol=0.7,
        evaluator=lambda iteration, trim: {
            "time_residual_s": 0.0,
            "neg_sto_residual": (1e-2, 5e-3, 1e-4)[iteration],
            "actual_rest_delta_plated_li_mol": -0.2,
        },
    )
    assert result["status"] == "indeterminate"
    assert len(result["iterations"]) == 3


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cell_ids": (8, 9)},
        {"sealed_test48_accessed": True},
        {"heldout_cell_ids_accessed": (13,)},
    ],
)
def test_zero_sealed_and_heldout_guard(kwargs: dict):
    with pytest.raises(ValueError):
        hd.validate_cell8_dev_scope(**kwargs)
    hd.validate_cell8_dev_scope()


def test_report_is_written_before_atomic_json_and_both_outputs_refuse_overwrite(tmp_path: Path, monkeypatch):
    order = []
    original_text = hd.write_text_exclusive
    original_json = hd.write_json_exclusive
    monkeypatch.setattr(hd, "render_report", lambda payload: "report first\n")

    def write_report(path: Path, content: str) -> Path:
        order.append("report")
        return original_text(path, content)

    def write_json(path: Path, payload: dict) -> Path:
        assert (path.parent / "hd_four_arm_contrast_report.md").is_file()
        order.append("json")
        return original_json(path, payload)

    monkeypatch.setattr(hd, "write_text_exclusive", write_report)
    monkeypatch.setattr(hd, "write_json_exclusive", write_json)
    report_path, json_path = hd.write_contrast_outputs(tmp_path, {"finite": 1.0})
    assert order == ["report", "json"]
    assert report_path.read_text() == "report first\n"
    assert json.loads(json_path.read_text()) == {"finite": 1.0}
    before = (report_path.read_bytes(), json_path.read_bytes())
    with pytest.raises(FileExistsError):
        hd.write_contrast_outputs(tmp_path, {"finite": 2.0})
    assert (report_path.read_bytes(), json_path.read_bytes()) == before


def test_existing_json_alone_blocks_any_report_write(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(hd, "render_report", lambda payload: "report\n")
    output_dir = tmp_path
    (output_dir / "hd_four_arm_contrast.json").write_text("{}\n")
    with pytest.raises(FileExistsError):
        hd.write_contrast_outputs(output_dir, {"finite": 1})
    assert not (output_dir / "hd_four_arm_contrast_report.md").exists()


@pytest.fixture(scope="session")
def cell8_context():
    data_root = Path(os.environ["BETABATTERY_DATA_DIR"]).resolve()
    results_root = Path(os.environ["BETABATTERY_RESULTS_DIR"]).resolve()
    assert data_root == hd.EXPECTED_DATA_ROOT.resolve()
    assert results_root == hd.EXPECTED_RESULTS_ROOT.resolve()
    return hd.load_cell8_pre_rpt400_context(
        repo_root=Path(__file__).resolve().parents[1],
        data_root=data_root,
        results_root=results_root,
    )


@pytest.fixture(scope="session")
def real_one_cycle_h_d(cell8_context):
    from cccv_simulation.spatial_average import corrected_spatial_averages

    rows = {}
    engines = {}
    with corrected_spatial_averages():
        for code in ("H", "D"):
            engine = hd._new_counterfactual_branch(cell8_context, code)
            rows[code] = hd._run_unified_cycle(
                engine,
                cycle_number=401,
                code=code,
                key=f"r5_hd_test_{code.lower()}_cycle401",
            )
            engines[code] = engine
    return rows, engines


def test_real_checkpoint_isolated_0p1c_probe_runs_four_charge_discharge_steps(cell8_context):
    from cccv_simulation.spatial_average import corrected_spatial_averages

    engine = hd._branch_copy(cell8_context["base_engine"])
    start_voltage = hd._last_scalar(engine.state, "Terminal voltage [V]")
    assert start_voltage == pytest.approx(2.5, abs=0.05)

    with corrected_spatial_averages():
        probe = hd._run_isolated_0p1c_discharge_probe(engine, arm_label="D_probe_test")

    assert probe["status"] == "completed"
    assert probe["step_count"] == 4
    assert probe["step_phases"] == [
        "RPT_charge_CC",
        "RPT_charge_CV",
        "RPT_discharge_CC",
        "RPT_discharge_CV",
    ]
    assert probe["all_events_completed"] is True
    assert probe["q_total_ah"] > 2.5
    assert probe["state_identity_unchanged"] is True
    assert abs(probe["conservation_gate"]["lithium_balance_residual_mol"]) < 1e-12
    assert abs(probe["conservation_gate"]["pore_volume_residual_m3"]) < 1e-15


def test_real_checkpoint_short_sham_stripping_compensation_reduces_overshoot(cell8_context):
    from cccv_simulation.spatial_average import corrected_spatial_averages

    base_engine = hd._branch_copy(cell8_context["base_engine"])
    start = hd._record_end_inventory(base_engine)
    start_neg = start["neg_sto_end"]
    n_neg_max = hd._last_scalar(
        base_engine.state,
        "Total lithium in primary phase in negative electrode [mol]",
    ) / start_neg
    gross = 2e-4
    target_neg = start_neg + gross / n_neg_max
    target_elapsed_s = 900.0  # about 624 s rest plus 276 s of 0.02C trim

    with corrected_spatial_averages():
        positive = hd._run_sham_trial(
            base_engine,
            code="D",
            arm_label="D_sham_positive_trim_test",
            target_elapsed_s=target_elapsed_s,
            target_neg_sto=target_neg,
            trim_li_mol=gross,
            iteration=0,
        )
        rest_delta = positive["actual_rest_delta_plated_li_mol"]
        compensated_trim = gross + rest_delta
        assert rest_delta < 0.0
        assert 0.0 < compensated_trim < gross
        compensated = hd._run_sham_trial(
            base_engine,
            code="D",
            arm_label="D_sham_stripping_compensated_test",
            target_elapsed_s=target_elapsed_s,
            target_neg_sto=target_neg,
            trim_li_mol=compensated_trim,
            iteration=1,
        )

    assert positive["trim_direction"] == "charge"
    assert compensated["trim_direction"] == "charge"
    assert positive["neg_sto_residual"] > 0.0
    assert 0.0 <= compensated["neg_sto_residual"] < positive["neg_sto_residual"]
    assert abs(compensated["neg_sto_residual"]) < abs(positive["neg_sto_residual"])
    for trial in (positive, compensated):
        assert trial["match_gate"]["time_matched"] is True
        assert all(gate["passed"] is True for gate in trial["conservation_gates"])
        assert trial["max_abs_lithium_residual_mol"] < 1e-12


def test_real_checkpoint_one_cycle_h_and_d_cc_cv_and_conservation(cell8_context, real_one_cycle_h_d):
    rows, _engines = real_one_cycle_h_d
    hd.validate_cell8_dev_scope(cell_ids=(cell8_context["pre_ckpt"].metadata["cell_id"],))
    for code in ("H", "D"):
        row = rows[code]
        assert row["cycle_number"] == 401
        assert row["protocol_code"] == code
        assert row["q_cc_ah"] > 0
        assert row["q_cv_ah"] >= 0
        assert row["q_total_ah"] == pytest.approx(row["q_cc_ah"] + row["q_cv_ah"])
        assert abs(row["lithium_balance_residual_mol"]) < 1e-12
        assert abs(row["pore_volume_residual_m3"]) < 1e-15


def test_real_checkpoint_counterfactual_rpt_batch0_accepts_cycle420_labeled_state(cell8_context, real_one_cycle_h_d):
    from cccv_simulation.rpt_protocol import nominal_rpt_batch_plan
    from cccv_simulation.spatial_average import corrected_spatial_averages

    _rows, engines = real_one_cycle_h_d
    engine = hd._branch_copy(engines["H"])
    # This is an integration check of the counterfactual cycle-420 entry contract,
    # using the native cell-8 checkpoint/forward state; the relabel is test-only.
    provenance = dict(engine.state_provenance)
    provenance.update(
        completed_cycle=420,
        completed_event="m_cycle_complete",
        rpt_cycle=None,
        protocol_code="H",
        state_kind="pybamm_solution",
        is_counterfactual=True,
        protocol_mode="counterfactual_cccv",
        upstream_protocol_mode="counterfactual_cccv",
        checkpoint_origin="counterfactual_simulated",
        test_only_cycle_420_label=True,
    )
    engine._state_provenance = provenance
    reference = cell8_context["reference"]
    plan = nominal_rpt_batch_plan(420, reference)
    assert plan["batch_count"] == 38 and plan["step_count"] == 144
    assert plan["batches"][0]["batch_index"] == 0
    with corrected_spatial_averages():
        result = hd.execute_counterfactual_rpt_batch(
            engine,
            plan["batches"][0],
            action_history=list(engine._counterfactual_action_history),
        )
        next_result = hd.execute_counterfactual_rpt_batch(
            engine,
            plan["batches"][1],
            action_history=list(engine._counterfactual_action_history),
        )
    assert result["duration_s"] > 0
    assert len(result["step_results"]) == len(plan["batches"][0]["steps"])
    assert all(row["event_completed"] is True for row in result["step_results"])
    gate = result["conservation_gate"]
    assert abs(gate["lithium_balance_residual_mol"]) < 1e-12
    assert abs(gate["pore_volume_residual_m3"]) < 1e-15
    assert engine.state_provenance["completed_cycle"] == 420
    assert engine.state_provenance["completed_event"] == "rpt420_batch_complete"
    assert engine.state_provenance["batch_index"] == 1
    assert engine.state_provenance["is_counterfactual"] is True
    assert all(row["event_completed"] is True for row in next_result["step_results"])
    assert abs(next_result["conservation_gate"]["lithium_balance_residual_mol"]) < 1e-12
    assert abs(next_result["conservation_gate"]["pore_volume_residual_m3"]) < 1e-15
