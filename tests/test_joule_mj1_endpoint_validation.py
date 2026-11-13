from __future__ import annotations

import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys

import pytest

from calibration.sbi_0p1c_observation import load_config
from calibration.joule_mj1_endpoint_sbi import decode_endpoint_11d_candidate
from scripts import joule_mj1_endpoint_validation as cli


INTERVAL_7D = (
    -17.84878198814392,
    -4.417028759479523,
    -6.632404381275177,
    -9.869258611679077,
    -14.198035718917847,
    -9.753960348129272,
    -22.991705774307253,
)
CELL_8_DRAW0_7D = (
    -17.354686737060547,
    -4.480254650115967,
    -6.829226970672607,
    -9.982715606689453,
    -16.487457275390625,
    -11.61657428741455,
    -21.640583038330078,
)


def _coordinates() -> list[float]:
    return [-13.0, -13.0, -5.0, -5.0, 2.0, 1.5, -3.0, 0.6, 0.55, 0.7, 0.2]


def _candidate(prior_config: dict, *, cell_id: int = 1) -> dict:
    decoded = decode_endpoint_11d_candidate(_coordinates(), prior_config=prior_config)
    return {
        "schema_version": 1,
        "purpose": "endpoint_rpt200_qv_conditioned_11d_candidate",
        "cell_id": cell_id,
        "rpt_cycle": 200,
        "draw_index": 0,
        "sampling_coordinates_11d": _coordinates(),
        "physical_parameters_by_name": dict(decoded.physical_parameters_by_name),
        "source": {"selected_model": "validation_nll_minimum"},
        "query_provenance": {
            "cell_id": cell_id,
            "rpt_cycle": 200,
            "source_member": None,
            "source_identity_verified": False,
            "measured_q0_event_verified": False,
        },
    }


def _checkpoint_metadata(*, cell_id: int = 1, seven_d: tuple[float, ...] = INTERVAL_7D) -> dict:
    return {
        "cell_id": cell_id,
        "rpt_cycle": 200,
        "batch": {
            "cell_id": cell_id,
            "rpt_cycle": 200,
            "kind": "full_charge",
            "mode_c_rate": 0.1,
        },
        "provenance": {
            "completed_event": "rpt200_full_charge_after_soc_pulses",
            "source_matched": False,
            "full_rpt_protocol_complete": False,
            "reference_id": "cell_1_fresh_first_logged_voltage",
        },
        "seven_d_log10_values": list(seven_d),
    }


def test_endpoint_candidate_json_keeps_one_complete_draw_and_checks_decoding(tmp_path):
    prior_config = load_config("configs/sbi_0p1c_prior.json")
    path = tmp_path / "candidate.json"
    payload = _candidate(prior_config)
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = cli._load_endpoint_candidate(path, prior_config=prior_config)

    assert loaded["draw_index"] == 0
    assert loaded["sampling_coordinates_11d"] == tuple(_coordinates())
    assert loaded["physical_parameters_by_name"] == payload["physical_parameters_by_name"]
    assert loaded["source"] == payload["source"]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("draw_index", 1, "draw_index=0"),
        ("cell_id", 0, "positive cell / RPT200"),
        ("rpt_cycle", 300, "positive cell / RPT200"),
        ("sampling_coordinates_11d", [0.0] * 10, "eleven finite coordinates"),
        ("purpose", "posterior_mean", "purpose"),
    ],
)
def test_endpoint_candidate_json_rejects_wrong_identity_or_not_draw_zero(
    tmp_path, field, value, message
):
    prior_config = load_config("configs/sbi_0p1c_prior.json")
    payload = _candidate(prior_config)
    payload[field] = value
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        cli._load_endpoint_candidate(path, prior_config=prior_config)


def test_endpoint_candidate_json_accepts_any_positive_cell_at_rpt200(tmp_path):
    prior_config = load_config("configs/sbi_0p1c_prior.json")
    path = tmp_path / "cell_8_candidate.json"
    payload = _candidate(prior_config, cell_id=8)
    path.write_text(json.dumps(payload), encoding="utf-8")

    loaded = cli._load_endpoint_candidate(path, prior_config=prior_config)

    assert loaded["cell_id"] == 8
    assert loaded["rpt_cycle"] == 200
    assert loaded["query_provenance"]["cell_id"] == 8


def test_observed_qv_uses_the_paired_cell_and_rpt_path(tmp_path):
    import numpy as np

    path = tmp_path / "LG_MJ1/observations/cell_8/rpt_200/observation_qv.npy"
    path.parent.mkdir(parents=True)
    expected = np.column_stack((
        np.linspace(0.0, 1.0, 100, dtype=np.float32),
        np.linspace(0.2, 0.8, 100, dtype=np.float32),
    )).astype(np.float32)
    np.save(path, expected)

    observed = cli._observed_qv(tmp_path, cell_id=8, rpt_cycle=200)

    np.testing.assert_array_equal(observed, expected)


def test_endpoint_candidate_json_rejects_decoded_values_that_do_not_match_coordinates(tmp_path):
    prior_config = load_config("configs/sbi_0p1c_prior.json")
    payload = _candidate(prior_config)
    payload["physical_parameters_by_name"]["eps_s_n"] = 0.9
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="does not match registered decoding"):
        cli._load_endpoint_candidate(path, prior_config=prior_config)


def test_interval_entry_restores_exact_cell_and_rpt_lookup():
    target = {
        "cell_id": 7,
        "start_rpt_cycle": 200,
        "end_rpt_cycle": 300,
        "initial_11d": {"sampling_coordinates": list(range(11))},
    }
    index = {
        "intervals": [
            {"cell_id": 7, "start_rpt_cycle": 100, "end_rpt_cycle": 200},
            target,
            {"cell_id": 8, "start_rpt_cycle": 200, "end_rpt_cycle": 300},
        ]
    }

    assert cli._interval_entry(index, 7, 200, 300) is target
    with pytest.raises(ValueError, match="cell 7 / RPT200->400"):
        cli._interval_entry(index, 7, 200, 400)


def test_long_run_consumer_reads_coordinates_from_registered_interval_index(
    monkeypatch, tmp_path
):
    import numpy as np

    from scripts import joule_mj1_endpoint_long_run as long_run

    coordinates = [-13.0, -13.0, -5.0, -5.0, 2.0, 1.5, -3.0, 0.6, 0.55, 0.7, 0.2]
    index_path = tmp_path / "interval_index.json"
    index_path.write_text(json.dumps({
        "intervals": [{
            "cell_id": 1,
            "start_rpt_cycle": 100,
            "end_rpt_cycle": 200,
            "initial_11d": {"sampling_coordinates": coordinates},
        }],
    }), encoding="utf-8")
    names = tuple(str(i) for i in range(11))
    forwarded: dict[str, object] = {}

    def request(condition, supplied_coordinates, *, prior_config):
        forwarded["coordinates"] = tuple(supplied_coordinates)
        return SimpleNamespace(
            sampling_parameter_names=names,
            sampling_coordinates_11d=tuple(supplied_coordinates),
            physical_parameters_by_name={name: i for i, name in enumerate(names)},
        )

    class Condition:
        def __init__(self, *, observation_qv, native_context):
            self.observation_qv = observation_qv
            self.native_context = native_context

    def prepare_endpoint_targets(**kwargs):
        forwarded["target_coordinates"] = kwargs["request"].sampling_coordinates_11d
        return "assembled without P2D construction"

    def fake_module(name: str, **members):
        value = ModuleType(name)
        value.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, value)

    fake_module(
        "calibration.joule_mj1_endpoint_sbi",
        EndpointRPTCondition=Condition,
        build_endpoint_state_mapping_request=request,
    )
    fake_module(
        "degradation.joule_mj1_endpoint_continuation",
        prepare_endpoint_targets=prepare_endpoint_targets,
    )
    fake_module(
        "degradation.joule_mj1_wetted_domain_forward",
        JouleMj1WettedDomainForward=object,
    )
    validation = SimpleNamespace(
        _interval_candidate=lambda *args: SimpleNamespace(
            parameter_values={"Initial SEI thickness [m]": 4.867e-9}
        ),
        _prior_names_and_config=lambda: (names, {}),
        _observed_qv=lambda _data_dir: np.zeros((100, 2), dtype=np.float32),
        _interval_entry=cli._interval_entry,
    )
    monkeypatch.setattr(long_run, "_sibling_validation", lambda: validation)
    config = {"assembly": {"candidate_spec": "configs/candidate.json"}}
    spec = {
        "cell_id": 1,
        "start_rpt_cycle": 100,
        "end_rpt_cycle": 200,
        "theta_log10": list(INTERVAL_7D),
        "candidate_role": "interval_posterior_mean",
    }
    hidden = {
        "solver_config": {"max_step_duration": 100.0, "var_pts": {}},
        "domain": {
            "amount_tolerance_mol": 1e-8,
            "volume_tolerance_m3": 1e-9,
            "ec_partial_molar_volume_m3_mol": 1e-5,
        },
        "reference": {"reference_id": "RPT200"},
        "solver_factory": lambda: object(),
        "method_contract": {},
    }
    checkpoint = SimpleNamespace(
        pending_handoff=object(),
        boundary=SimpleNamespace(accessible_fraction=0.9),
        mechanical_lam_increment_mol=0.0,
    )

    assemble = long_run._build_assemble(
        config=config,
        spec=spec,
        effective={"interval_pilot": {}},
        hidden=hidden,
        data_dir=tmp_path / "data",
        interval_index_path=index_path,
    )
    assembled = assemble(checkpoint, SimpleNamespace(cell_id=1, rpt_cycle=200))

    assert assembled == "assembled without P2D construction"
    assert forwarded["coordinates"] == tuple(coordinates)
    assert forwarded["target_coordinates"] == tuple(coordinates)


def test_endpoint_checkpoint_loader_uses_explicit_json_path(monkeypatch, tmp_path):
    loaded_paths: list[Path] = []

    def load_endpoint_checkpoint(path):
        loaded_paths.append(Path(path))
        return "checkpoint"

    endpoint_state = ModuleType("degradation.joule_mj1_endpoint_state")
    endpoint_state.load_endpoint_checkpoint = load_endpoint_checkpoint
    endpoint_state.NativeEndpointContext = SimpleNamespace(
        from_rpt_checkpoint=lambda value: ("context", value)
    )
    monkeypatch.setitem(sys.modules, "degradation.joule_mj1_endpoint_state", endpoint_state)
    checkpoint_path = tmp_path / "endpoint_full_charge" / "endpoint_checkpoint.json"
    checkpoint_path.parent.mkdir()
    checkpoint_path.touch()

    checkpoint, context = cli._load_endpoint_checkpoint(checkpoint_path)

    assert checkpoint == "checkpoint"
    assert context == ("context", "checkpoint")
    assert loaded_paths == [checkpoint_path]


def test_checkpoint_metadata_retains_single_batch_and_source_status(tmp_path):
    path = tmp_path / "endpoint_checkpoint.json"
    path.write_text(json.dumps(_checkpoint_metadata()), encoding="utf-8")

    metadata = cli._validate_endpoint_checkpoint_metadata(path)

    assert metadata["cell_id"] == 1
    assert metadata["rpt_cycle"] == 200
    assert metadata["completed_event"] == "rpt200_full_charge_after_soc_pulses"
    assert metadata["source_matched"] is False
    assert metadata["full_rpt_protocol_complete"] is False

    context = SimpleNamespace(
        cell_id=1,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        soc_zero_anchor_discharge_capacity_ah=None,
        model_time_s=66985.9,
        seven_d_log10_values=INTERVAL_7D,
    )
    cli._validate_endpoint_checkpoint_context(context, metadata)
    context.seven_d_log10_values = (*INTERVAL_7D[:-1], INTERVAL_7D[-1] + 1e-6)
    with pytest.raises(ValueError, match="differs from checkpoint-recorded 7D"):
        cli._validate_endpoint_checkpoint_context(context, metadata)


def test_checkpoint_metadata_pairs_expected_nondefault_cell_and_keeps_rpt200_phase(tmp_path):
    path = tmp_path / "cell_8_endpoint_checkpoint.json"
    path.write_text(json.dumps(_checkpoint_metadata(cell_id=8)), encoding="utf-8")

    metadata = cli._validate_endpoint_checkpoint_metadata(path, expected_cell_id=8)
    context = SimpleNamespace(
        cell_id=8,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        soc_zero_anchor_discharge_capacity_ah=None,
        seven_d_log10_values=INTERVAL_7D,
    )
    cli._validate_endpoint_checkpoint_context(context, metadata)

    with pytest.raises(ValueError, match="cell 1 / RPT200"):
        cli._validate_endpoint_checkpoint_metadata(path)


@pytest.mark.parametrize(
    ("path_update", "message"),
    [
        ({"rpt_cycle": 100}, "cell 1 / RPT200"),
        ({"provenance": {"completed_event": "rpt100_full_charge"}}, "completed event"),
        ({"provenance": {"source_matched": True}}, "source_matched status"),
        ({"provenance": {"full_rpt_protocol_complete": True}}, "complete RPT"),
    ],
)
def test_checkpoint_metadata_rejects_old_or_upgraded_identity(tmp_path, path_update, message):
    payload = _checkpoint_metadata()
    for key, value in path_update.items():
        if key == "provenance":
            payload[key].update(value)
        else:
            payload[key] = value
    path = tmp_path / "endpoint_checkpoint.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        cli._validate_endpoint_checkpoint_metadata(path)


def test_parser_exposes_separate_candidate_and_checkpoint_inputs(tmp_path):
    parser = cli.build_parser()

    args = parser.parse_args([
        "--config", str(tmp_path / "config.json"),
        "--candidate-spec", str(tmp_path / "seven_d.json"),
        "--endpoint-candidate", str(tmp_path / "endpoint_11d.json"),
        "--checkpoint", str(tmp_path / "endpoint_checkpoint.json"),
        "--output-dir", str(tmp_path / "run"),
        "--stage", "continuation",
    ])

    assert args.endpoint_candidate == tmp_path / "endpoint_11d.json"
    assert args.checkpoint == tmp_path / "endpoint_checkpoint.json"


@pytest.mark.parametrize(
    ("cell_id", "seven_d_role", "seven_d_values", "protocol_history"),
    [
        (1, "interval_posterior_mean", INTERVAL_7D, "DMMMM"),
        (8, "posterior_validation_draw", CELL_8_DRAW0_7D, "DMMHD"),
    ],
)
def test_continuation_passes_cell_draw_and_role_and_keeps_source_checkpoint_read_only(
    monkeypatch, tmp_path, cell_id, seven_d_role, seven_d_values, protocol_history
):
    import numpy as np

    names = tuple(
        item["name"]
        for item in load_config("configs/sbi_0p1c_prior.json")["prior"]["parameters"]
    )
    coordinates = tuple(_coordinates())
    source_path = (
        tmp_path / f"cell_{cell_id}" / "endpoint_full_charge" / "endpoint_checkpoint.json"
    )
    source_path.parent.mkdir(parents=True)
    source_path.write_text(
        json.dumps(_checkpoint_metadata(cell_id=cell_id, seven_d=seven_d_values)),
        encoding="utf-8",
    )
    output_dir = tmp_path / "new_run"
    checkpoint = SimpleNamespace(
        pending_handoff=object(),
        boundary=SimpleNamespace(accessible_fraction=0.9),
        mechanical_lam_increment_mol=0.0,
    )
    context = SimpleNamespace(
        cell_id=cell_id,
        soc_zero_anchor_discharge_capacity_ah=None,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        model_time_s=1000.0,
        seven_d_log10_values=seven_d_values,
    )
    loaded_checkpoint_paths: list[Path] = []
    monkeypatch.setattr(
        cli,
        "_load_endpoint_checkpoint",
        lambda path: (loaded_checkpoint_paths.append(Path(path)) or (checkpoint, context)),
    )
    forwarded: dict[str, object] = {}
    def interval_candidate(config, hidden, seven_d, *, seven_d_role):
        forwarded["interval_seven_d_role"] = seven_d_role
        return SimpleNamespace(
            parameter_values={"Initial SEI thickness [m]": 4.867e-9}
        )

    monkeypatch.setattr(cli, "_interval_candidate", interval_candidate)
    monkeypatch.setattr(cli, "_prior_names_and_config", lambda: (names, {}))
    def observed_qv(data_dir, *, cell_id, rpt_cycle):
        forwarded["observed_identity"] = (cell_id, rpt_cycle)
        return np.zeros((100, 2), dtype=np.float32)

    monkeypatch.setattr(cli, "_observed_qv", observed_qv)

    class Condition:
        def __init__(self, *, observation_qv, native_context):
            self.observation_qv = observation_qv
            self.native_context = native_context

    def build_request(condition, supplied_coordinates, *, prior_config):
        forwarded["coordinates"] = tuple(supplied_coordinates)
        return SimpleNamespace(
            sampling_parameter_names=names,
            sampling_coordinates_11d=tuple(supplied_coordinates),
            physical_parameters_by_name={name: i for i, name in enumerate(names)},
        )

    def build_candidate(**kwargs):
        forwarded["endpoint_physical_values"] = dict(kwargs["physical_parameters_by_name"])
        forwarded["endpoint_seven_d_role"] = kwargs["seven_d_role"]
        return SimpleNamespace(
            parameter_values={"endpoint candidate": True},
            seven_d_role=kwargs["seven_d_role"],
        )

    class Forward:
        def __init__(self, **kwargs):
            forwarded["forward_parameters"] = kwargs["full_parameter_values"]

    preparation = SimpleNamespace(
        status="completed", as_record=lambda: {"status": "completed"}
    )
    cycle = SimpleNamespace(
        status="completed", as_record=lambda: {"status": "completed"}
    )

    class Engine:
        _model_time_s = 12.0

        def prepare_from_rpt_endpoint(self):
            return preparation

        def run_cycle(self, action):
            forwarded["action"] = tuple(action)
            return cycle

    failed_rpt_result = {
        "status": "cycle_solver_failed",
        "failure_message": "IDA step failed",
        "failure_traceback": "complete RPT failure traceback",
        "batches": [
            {
                "batch": {"batch_index": 0, "kind": "full_discharge", "mode_c_rate": 0.1},
                "status": "cycle_solver_failed",
                "forward": {
                    "failure_message": "IDA step failed",
                    "failure_traceback": "batch traceback",
                    "step_results": [],
                },
            }
        ],
    }
    workflow_result = {
        "status": "completed",
        "corrected": SimpleNamespace(
            state_kind="explicit_endpoint_state_correction",
            delta_particle_lithium_mol=0.0,
            inventories_before={},
            inventories_after={},
            provenance={},
        ),
        "corrected_handoff_delta": {},
        "qv_diagnostic": {},
        "engine": Engine(),
        "anchor": 2.9,
    }

    def run_endpoint_rpt_and_prepare(request, **kwargs):
        forwarded["request_coordinates"] = tuple(request.sampling_coordinates_11d)
        forwarded["source_handoff"] = kwargs["rpt_run_kwargs"]["handoff"]
        forwarded["engine_seven_d_role"] = kwargs["engine_kwargs"]["seven_d_source"]["role"]
        return workflow_result

    def module(name: str, **members):
        value = ModuleType(name)
        value.__dict__.update(members)
        monkeypatch.setitem(sys.modules, name, value)
        return value

    module(
        "degradation.joule_mj1_endpoint_initial_state",
        run_endpoint_rpt_and_prepare=run_endpoint_rpt_and_prepare,
    )
    module(
        "calibration.joule_mj1_endpoint_sbi",
        EndpointRPTCondition=Condition,
        build_endpoint_state_mapping_request=build_request,
    )
    module(
        "degradation.joule_mj1_7d_fixed_parameters",
        build_endpoint_fixed_parameter_candidate=build_candidate,
    )
    module(
        "degradation.joule_mj1_mscc",
        validate_mscc_action=lambda action: tuple(float(value) for value in action),
    )
    module(
        "degradation.joule_mj1_wetted_domain_forward",
        JouleMj1WettedDomainForward=Forward,
    )

    candidate = {
        "schema_version": 1,
        "purpose": "endpoint_rpt200_qv_conditioned_11d_candidate",
        "cell_id": cell_id,
        "rpt_cycle": 200,
        "draw_index": 0,
        "sampling_coordinates_11d": coordinates,
        "physical_parameters_by_name": {name: i for i, name in enumerate(names)},
        "source": {"posterior_artifact": "model/11D/selected/posterior.pt"},
        "query_provenance": {
            "cell_id": cell_id,
            "rpt_cycle": 200,
            "source_member": None,
            "source_identity_verified": False,
            "measured_q0_event_verified": False,
        },
    }
    hidden = {
        "solver_factory": lambda: object(),
        "solver_config": {"max_step_duration": 100.0, "var_pts": {"x_n": 5}},
        "domain": {
            "amount_tolerance_mol": 1e-8,
            "volume_tolerance_m3": 1e-9,
            "ec_partial_molar_volume_m3_mol": 1e-5,
        },
        "method_contract": {},
        "reference": {"reference_id": "fresh"},
    }
    spec = {
        "cell_id": cell_id,
        "start_rpt_cycle": 100,
        "end_rpt_cycle": 200,
        "candidate_role": seven_d_role,
        "protocol_history": protocol_history,
        "protocol_code": "M",
        "theta_log10": list(seven_d_values),
    }

    result = cli._run_continuation_stage(
        {},
        hidden,
        candidate_spec=spec,
        endpoint_candidate_spec=candidate,
        checkpoint_path=source_path,
        data_dir=tmp_path / "data",
        action=cli.MSCC_ACTION,
    )

    assert result["status"] == "completed"
    assert forwarded["observed_identity"] == (cell_id, 200)
    assert forwarded["coordinates"] == coordinates
    assert forwarded["request_coordinates"] == coordinates
    assert forwarded["endpoint_physical_values"] == candidate["physical_parameters_by_name"]
    assert forwarded["action"] == cli.MSCC_ACTION
    assert forwarded["endpoint_seven_d_role"] == seven_d_role
    assert forwarded["engine_seven_d_role"] == seven_d_role
    assert forwarded["interval_seven_d_role"] == seven_d_role
    assert loaded_checkpoint_paths == [source_path]
    assert forwarded["source_handoff"] is checkpoint.pending_handoff
    assert result["candidate"]["endpoint_draw_index"] == 0
    assert result["candidate"]["endpoint_candidate_input"]["query_provenance"] == candidate["query_provenance"]
    assert result["checkpoint"]["path"] == str(source_path)
    assert json.loads(source_path.read_text(encoding="utf-8")) == _checkpoint_metadata(
        cell_id=cell_id, seven_d=seven_d_values
    )
    assert not output_dir.exists()

    wrong_seven_d = dict(
        spec, theta_log10=[*seven_d_values[:-1], seven_d_values[-1] + 1e-6]
    )
    with pytest.raises(ValueError, match="differs from the source checkpoint's fixed 7D"):
        cli._run_continuation_stage(
            {},
            hidden,
            candidate_spec=wrong_seven_d,
            endpoint_candidate_spec=candidate,
            checkpoint_path=source_path,
            data_dir=tmp_path / "data",
            action=cli.MSCC_ACTION,
        )

    workflow_result.update(
        status="rpt_failed",
        rpt=failed_rpt_result,
        failure_message=None,
        qv_diagnostic=None,
    )
    failed_result = cli._run_continuation_stage(
        {},
        hidden,
        candidate_spec=spec,
        endpoint_candidate_spec=candidate,
        checkpoint_path=source_path,
        data_dir=tmp_path / "data",
        action=cli.MSCC_ACTION,
    )
    assert failed_result["rpt_result"] == failed_rpt_result
    assert failed_result["failure_message"] == "IDA step failed"
    assert failed_result["failure_traceback"] == "complete RPT failure traceback"
    assert failed_result["preparation"]["status"] == "not_attempted"
    assert failed_result["mscc_cycle"]["status"] == "not_attempted"
    assert failed_result["qv_diagnostic"] is None


def test_main_continuation_separates_existing_checkpoint_and_new_output(
    monkeypatch, tmp_path
):
    prior_config = load_config("configs/sbi_0p1c_prior.json")
    candidate_path = tmp_path / "endpoint_candidate.json"
    candidate_path.write_text(json.dumps(_candidate(prior_config)), encoding="utf-8")
    checkpoint_path = tmp_path / "existing" / "endpoint_checkpoint.json"
    checkpoint_path.parent.mkdir()
    checkpoint_path.write_text(json.dumps(_checkpoint_metadata()), encoding="utf-8")
    output_dir = tmp_path / "new_result"
    captured: dict[str, object] = {}
    monkeypatch.setattr(cli, "_prior_names_and_config", lambda: (
        tuple(item["name"] for item in prior_config["prior"]["parameters"]),
        prior_config,
    ))
    monkeypatch.setattr(cli, "_hidden_inputs", lambda *args, **kwargs: {
        "reference": {"reference_id": "RPT200 fresh proxy"},
    })

    def run_continuation(config, hidden, **kwargs):
        captured.update(kwargs)
        return {"status": "completed", "candidate": {"draw_index": 0}}

    monkeypatch.setattr(cli, "_run_continuation_stage", run_continuation)
    monkeypatch.setattr(cli, "_plot", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joule_mj1_endpoint_validation.py",
            "--config", "configs/joule_mj1_7d_simulation.json",
            "--candidate-spec", "configs/joule_mj1_endpoint_interval_candidate.json",
            "--endpoint-candidate", str(candidate_path),
            "--checkpoint", str(checkpoint_path),
            "--output-dir", str(output_dir),
            "--data-root", str(tmp_path / "data"),
            "--results-root", str(tmp_path / "results"),
            "--stage", "continuation",
        ],
    )

    assert cli.main() == 0

    assert captured["checkpoint_path"] == checkpoint_path.resolve()
    assert captured["endpoint_candidate_spec"]["draw_index"] == 0
    assert captured["action"] == cli.MSCC_ACTION
    assert captured["data_dir"] == (tmp_path / "data").resolve()
    assert (output_dir / "validation_summary.json").is_file()
    assert json.loads(checkpoint_path.read_text(encoding="utf-8")) == _checkpoint_metadata()
    assert sorted(path.name for path in checkpoint_path.parent.iterdir()) == [
        "endpoint_checkpoint.json"
    ]


def test_main_rejects_cross_cell_candidate_checkpoint_spec_pairing(monkeypatch, tmp_path):
    prior_config = load_config("configs/sbi_0p1c_prior.json")
    candidate_path = tmp_path / "cell_8_candidate.json"
    candidate_path.write_text(
        json.dumps(_candidate(prior_config, cell_id=8)), encoding="utf-8"
    )
    output_dir = tmp_path / "no_output"
    monkeypatch.setattr(cli, "_prior_names_and_config", lambda: (
        tuple(item["name"] for item in prior_config["prior"]["parameters"]),
        prior_config,
    ))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joule_mj1_endpoint_validation.py",
            "--config", "configs/joule_mj1_7d_simulation.json",
            "--candidate-spec", "configs/joule_mj1_endpoint_interval_candidate.json",
            "--endpoint-candidate", str(candidate_path),
            "--checkpoint", str(tmp_path / "cell_8_checkpoint.json"),
            "--output-dir", str(output_dir),
            "--stage", "continuation",
        ],
    )

    with pytest.raises(SystemExit):
        cli.main()

    assert not output_dir.exists()


def test_main_rejects_candidate_spec_for_a_different_cell(monkeypatch, tmp_path):
    prior_config = load_config("configs/sbi_0p1c_prior.json")
    candidate_path = tmp_path / "cell_8_candidate.json"
    candidate_path.write_text(
        json.dumps(_candidate(prior_config, cell_id=8)), encoding="utf-8"
    )
    output_dir = tmp_path / "no_output"
    monkeypatch.setattr(cli, "_prior_names_and_config", lambda: (
        tuple(item["name"] for item in prior_config["prior"]["parameters"]),
        prior_config,
    ))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joule_mj1_endpoint_validation.py",
            "--config", "configs/joule_mj1_7d_simulation.json",
            "--candidate-spec", "configs/joule_mj1_endpoint_interval_candidate.json",
            "--endpoint-candidate", str(candidate_path),
            "--checkpoint", str(tmp_path / "cell_8_checkpoint.json"),
            "--output-dir", str(output_dir),
            "--stage", "continuation",
        ],
    )

    with pytest.raises(SystemExit):
        cli.main()

    assert not output_dir.exists()


def test_main_does_not_create_plots_when_rpt_tail_fails(monkeypatch, tmp_path):
    import numpy as np

    prior_config = load_config("configs/sbi_0p1c_prior.json")
    candidate_path = tmp_path / "endpoint_candidate.json"
    candidate_path.write_text(json.dumps(_candidate(prior_config)), encoding="utf-8")
    checkpoint_path = tmp_path / "endpoint_checkpoint.json"
    checkpoint_path.write_text(json.dumps(_checkpoint_metadata()), encoding="utf-8")
    output_dir = tmp_path / "failed_result"
    plot_calls = []
    monkeypatch.setattr(cli, "_prior_names_and_config", lambda: (
        tuple(item["name"] for item in prior_config["prior"]["parameters"]),
        prior_config,
    ))
    monkeypatch.setattr(cli, "_hidden_inputs", lambda *args, **kwargs: {
        "reference": {"reference_id": "cell_1_fresh_first_logged_voltage"},
    })
    monkeypatch.setattr(cli, "_run_continuation_stage", lambda *args, **kwargs: {
        "status": "rpt_failed",
        "rpt_result": {
            "status": "cycle_solver_failed",
            "failed_step_values": np.asarray([1.0, np.nan]),
        },
        "preparation": {"status": "not_attempted"},
        "mscc_cycle": {"status": "not_attempted"},
        "qv_diagnostic": None,
    })
    monkeypatch.setattr(cli, "_plot", lambda *args, **kwargs: plot_calls.append(args))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joule_mj1_endpoint_validation.py",
            "--config", "configs/joule_mj1_7d_simulation.json",
            "--candidate-spec", "configs/joule_mj1_endpoint_interval_candidate.json",
            "--endpoint-candidate", str(candidate_path),
            "--checkpoint", str(checkpoint_path),
            "--output-dir", str(output_dir),
            "--data-root", str(tmp_path / "data"),
            "--results-root", str(tmp_path / "results"),
            "--stage", "continuation",
        ],
    )

    assert cli.main() == 1

    summary = json.loads((output_dir / "validation_summary.json").read_text())
    assert summary["status"] == "rpt_failed"
    assert summary["continuation"]["rpt_result"]["status"] == "cycle_solver_failed"
    assert summary["continuation"]["rpt_result"]["failed_step_values"] == [
        1.0, {"nonfinite_value": "nan"}
    ]
    assert plot_calls == []
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "validation_summary.json"
    ]


def test_main_refuses_existing_output_without_writing_into_it(monkeypatch, tmp_path):
    output_dir = tmp_path / "existing_result"
    output_dir.mkdir()
    sentinel = output_dir / "keep.json"
    sentinel.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joule_mj1_endpoint_validation.py",
            "--output-dir", str(output_dir),
            "--stage", "continuation",
        ],
    )

    with pytest.raises(SystemExit):
        cli.main()

    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert sorted(path.name for path in output_dir.iterdir()) == ["keep.json"]


def test_main_dry_run_preserves_unverified_query_flags_and_does_not_create_output(
    monkeypatch, capsys, tmp_path
):
    prior_config = load_config("configs/sbi_0p1c_prior.json")
    candidate_payload = _candidate(prior_config)
    candidate_path = tmp_path / "endpoint_candidate.json"
    candidate_path.write_text(json.dumps(candidate_payload), encoding="utf-8")
    checkpoint_path = tmp_path / "endpoint_checkpoint.json"
    checkpoint_path.write_text(json.dumps(_checkpoint_metadata()), encoding="utf-8")
    output_dir = tmp_path / "dry_run_output"
    monkeypatch.setattr(cli, "_prior_names_and_config", lambda: (
        tuple(item["name"] for item in prior_config["prior"]["parameters"]),
        prior_config,
    ))
    monkeypatch.setattr(cli, "_hidden_inputs", lambda *args, **kwargs: {
        "reference": {"reference_id": "cell_1_fresh_first_logged_voltage"},
    })
    native_context = SimpleNamespace(
        cell_id=1,
        rpt_cycle=200,
        source_phase="rpt200_full_charge_after_soc_pulses",
        soc_zero_anchor_discharge_capacity_ah=None,
        model_time_s=66985.9,
        seven_d_log10_values=INTERVAL_7D,
    )
    monkeypatch.setattr(cli, "_load_endpoint_checkpoint", lambda path: (None, native_context))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joule_mj1_endpoint_validation.py",
            "--config", "configs/joule_mj1_7d_simulation.json",
            "--candidate-spec", "configs/joule_mj1_endpoint_interval_candidate.json",
            "--endpoint-candidate", str(candidate_path),
            "--checkpoint", str(checkpoint_path),
            "--output-dir", str(output_dir),
            "--stage", "continuation",
            "--dry-run",
        ],
    )

    assert cli.main() == 0

    dry_run = json.loads(capsys.readouterr().out)
    assert dry_run["checkpoint_provenance"]["source_matched"] is False
    assert dry_run["checkpoint_provenance"]["full_rpt_protocol_complete"] is False
    assert dry_run["native_context"]["cell_id"] == 1
    assert dry_run["native_context"]["rpt_cycle"] == 200
    assert dry_run["native_context"]["seven_d_log10_values"] == list(INTERVAL_7D)
    assert dry_run["query_provenance"]["source_identity_verified"] is False
    assert dry_run["query_provenance"]["measured_q0_event_verified"] is False
    assert dry_run["endpoint_candidate"]["draw_index"] == 0
    assert not output_dir.exists()


def test_main_requires_paired_endpoint_candidate_and_checkpoint(monkeypatch, tmp_path):
    output_dir = tmp_path / "no_output"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joule_mj1_endpoint_validation.py",
            "--output-dir", str(output_dir),
            "--stage", "continuation",
            "--checkpoint", str(tmp_path / "checkpoint.json"),
        ],
    )

    with pytest.raises(SystemExit):
        cli.main()

    assert not output_dir.exists()


def test_main_interval_only_marks_successful_wrapper_completed(monkeypatch, tmp_path):
    output_dir = tmp_path / "interval_run"
    monkeypatch.setattr(cli, "_hidden_inputs", lambda *args, **kwargs: {})

    def run_interval_stage(config, *, candidate_spec, output_dir, data_dir, results_dir):
        output_dir.mkdir(parents=True)
        (output_dir / "summary.json").write_text(
            json.dumps({"status": "completed"}), encoding="utf-8"
        )
        return 0

    monkeypatch.setattr(cli, "run_interval_stage", run_interval_stage)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "joule_mj1_endpoint_validation.py",
            "--config", "configs/joule_mj1_7d_simulation.json",
            "--candidate-spec", "configs/joule_mj1_endpoint_interval_candidate.json",
            "--output-dir", str(output_dir),
            "--data-root", str(tmp_path / "data"),
            "--results-root", str(tmp_path / "results"),
            "--stage", "interval",
        ],
    )

    assert cli.main() == 0

    wrapper = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    assert wrapper["status"] == "completed"
    assert wrapper["interval_return_code"] == 0
    assert "continuation" not in wrapper
