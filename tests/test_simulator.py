import pytest
import numpy as np
import degradation.simulator as simulator
from degradation.protocol import parse_protocol
from degradation.simulator import (
    CoupledDegradationSimulator,
    DegradationModelConfig,
    ProtocolConfig,
    compute_average_dcir_from_steps,
    compute_average_dcir_from_steps_or_none,
    collect_pul_dcir_until_invalid,
    cycles_for_checkpoint,
    get_cycle_tuple,
)


class FakeStep:
    def __init__(self, voltage, current, discharge_capacity=None):
        self.values = {
            "Terminal voltage [V]": np.asarray(voltage, dtype=float),
            "Current [A]": np.asarray(current, dtype=float),
            "Discharge capacity [A.h]": np.asarray(
                discharge_capacity if discharge_capacity is not None else np.arange(len(voltage)),
                dtype=float,
            ),
        }

    def __getitem__(self, variable):
        class Variable:
            def __init__(self, entries):
                self.entries = entries

        return Variable(self.values[variable])


class EmptySolution:
    pass


def test_active_rpt_dcir_resolver_does_not_require_legacy_pulse_keys():
    steps = list(range(10))
    extractors = {
        "dcir_reference_discharge_step_index": 4,
        "dcir_measure_step_index": 9,
    }

    assert simulator.resolve_rpt_dcir_steps(steps, rpt_offset=0, extractors=extractors) == (4, 9)


def test_two_rate_dcir_interpolates_50_percent_soc_voltage_and_current_difference():
    reference = FakeStep([4.0, 3.8, 3.6], [-0.5, -0.5, -0.5], [0.0, 2.5, 5.0])
    measurement = FakeStep([3.9, 3.65, 3.4], [-1.5, -1.5, -1.5], [0.0, 2.5, 5.0])

    assert simulator.compute_two_rate_dcir_at_soc(reference, measurement) == pytest.approx(0.15)


def test_two_rate_dcir_rejects_near_zero_current_difference():
    reference = FakeStep([4.0, 3.8, 3.6], [-0.5, -0.5, -0.5], [0.0, 2.5, 5.0])
    measurement = FakeStep([3.9, 3.65, 3.4], [-0.5, -0.5, -0.5], [0.0, 2.5, 5.0])

    with pytest.raises(RuntimeError, match="current difference"):
        simulator.compute_two_rate_dcir_at_soc(reference, measurement)


def test_configured_okane_model_uses_marquis_ocp_functions():
    config = DegradationModelConfig.from_config_file("configs/degradation_config.json")
    assert config.parameter_set == "OKane2023"
    assert config.ocp_parameter_set == "Marquis2019"

    sim = CoupledDegradationSimulator(config, ProtocolConfig(n_checkpoints=0))
    parameter_values = sim.build_parameter_values({})
    marquis_values = simulator.load_parameter_values_helper("Marquis2019")

    for key in [
        "Negative electrode OCP [V]",
        "Negative electrode OCP entropic change [V.K-1]",
        "Positive electrode OCP [V]",
        "Positive electrode OCP entropic change [V.K-1]",
    ]:
        assert parameter_values[key] is marquis_values[key]


def test_configured_model_sets_initial_electrochemical_fractions_to_discharge():
    config = DegradationModelConfig.from_config_file("configs/degradation_config.json")
    assert config.initial_soc is None
    assert config.initial_stoichiometry_soc == pytest.approx(0.002)

    sim = CoupledDegradationSimulator(config, ProtocolConfig(n_checkpoints=0))
    parameter_values = sim.build_parameter_values({})

    x_n = (
        parameter_values["Initial concentration in negative electrode [mol.m-3]"]
        / parameter_values["Maximum concentration in negative electrode [mol.m-3]"]
    )
    x_p = (
        parameter_values["Initial concentration in positive electrode [mol.m-3]"]
        / parameter_values["Maximum concentration in positive electrode [mol.m-3]"]
    )
    assert x_n < 0.01
    assert x_p > 0.8


def test_oxford_geometry_uses_kokam_envelope_and_parallel_layers():
    config = DegradationModelConfig.from_config_file("configs/degradation_config.json")
    sim = CoupledDegradationSimulator(config, ProtocolConfig(n_checkpoints=0))
    parameter_values = sim.build_parameter_values({})

    assert parameter_values["Electrode height [m]"] == pytest.approx(0.0585)
    assert parameter_values["Electrode width [m]"] == pytest.approx(0.0335)
    assert parameter_values["Negative electrode thickness [m]"] == pytest.approx(0.0001)
    assert parameter_values["Positive electrode thickness [m]"] == pytest.approx(0.0001)
    assert parameter_values["Separator thickness [m]"] == pytest.approx(0.000025)
    assert parameter_values["Cell volume [m3]"] == pytest.approx(9.79875e-6)
    assert parameter_values["Number of electrodes connected in parallel to make a cell"] == pytest.approx(11)
    assert parameter_values["Negative electrode active material volume fraction"] == pytest.approx(0.716)
    assert parameter_values["Positive electrode active material volume fraction"] == pytest.approx(0.635)
    assert parameter_values["Negative electrode porosity"] == pytest.approx(0.25639316407624945)
    assert parameter_values["Positive electrode porosity"] == pytest.approx(0.365)
    assert parameter_values["Separator porosity"] == pytest.approx(0.47)
    assert parameter_values["Maximum concentration in negative electrode [mol.m-3]"] == pytest.approx(32544.0)
    assert parameter_values["Maximum concentration in positive electrode [mol.m-3]"] == pytest.approx(52787.0)


def test_parse_protocol_simple():
    cfg = {"charge_c_rate": 1.5, "max_voltage_v": 4.2, "cutoff_current_a": 0.05}
    steps = parse_protocol(cfg)
    assert len(steps) == 2
    assert "Charge at 1.5C until 4.2V" in steps[0]
    assert "Hold at 4.2V until 0.05A" in steps[1]

def test_simulator_run():
    # Coarse grid and extremely short steps to run pybamm in <3 seconds
    model_cfg = DegradationModelConfig(
        parameter_set="OKane2023",
        var_pts={"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 10, "r_p": 10}
    )
    protocol_cfg = ProtocolConfig(
        cycles_per_checkpoint=1,
        n_checkpoints=1,
        ageing_cycle_steps=["Charge at 1C for 2 seconds"],
        rpt_steps=[
            "Rest for 1 second",
            "Discharge at 0.1C for 1 second",
        ],
        rpt_extractors={
            "capacity_step_index": 1,
            "dcir_rest_step_index": 1,
            "dcir_pulse_step_index": 1,
            "hppc_pulse_step_index": 1,
            "low_rate_discharge_step_index": 1,
            "low_rate_charge_step_index": 1,
            "pulse_pairs": [],
        }
    )
    
    sim = CoupledDegradationSimulator(model_config=model_cfg, protocol=protocol_cfg)
    summary, traces, features = sim.run()
    
    assert len(summary) == 1
    assert "soh_pct" in summary.columns
    assert "r50_ohm" in summary.columns
    assert "capacity_01c_ah" in summary.columns


def test_simulator_run_includes_bol_checkpoint_zero_when_enabled():
    model_cfg = DegradationModelConfig(
        parameter_set="OKane2023",
        var_pts={"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 10, "r_p": 10}
    )
    protocol_cfg = ProtocolConfig(
        cycles_per_checkpoint=1,
        n_checkpoints=1,
        include_bol_rpt=True,
        bol_steps=[
            "Charge at 0.2C for 1 second or until 4.2 V",
            "Hold at 4.2 V until C/100",
            "Rest for 1 second",
            "Discharge at 0.2C for 1 second or until 2.5 V",
            "Rest for 1 second",
        ],
        bol_repeats=1,
        ageing_cycle_steps=["Charge at 1C for 2 seconds"],
        rpt_steps=[
            "Rest for 1 second",
            "Discharge at 0.1C for 1 second",
        ],
        rpt_extractors={
            "capacity_step_index": 1,
            "dcir_rest_step_index": 1,
            "dcir_pulse_step_index": 1,
            "hppc_pulse_step_index": 1,
            "low_rate_discharge_step_index": 1,
            "low_rate_charge_step_index": 1,
            "pulse_pairs": [],
        }
    )

    sim = CoupledDegradationSimulator(model_config=model_cfg, protocol=protocol_cfg)
    summary, traces, _ = sim.run()

    assert summary["checkpoint"].tolist() == [0, 1]
    cp0_trace = traces[(traces["checkpoint"] == 0) & (traces["trace_role"] == "low_rate_discharge")]
    assert not cp0_trace.empty
    assert summary.iloc[0]["r50_ohm"] > 0.0


def test_extract_cycle_artifacts_can_disable_resistance_outputs():
    model_cfg = DegradationModelConfig(
        parameter_set="Marquis2019",
        model_options={"SEI": "none", "thermal": "isothermal"},
        initial_soc=0.5,
        var_pts={"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 5, "r_p": 5},
    )
    protocol_cfg = ProtocolConfig(
        cycles_per_checkpoint=1,
        n_checkpoints=1,
        ageing_cycle_steps=["Charge at 1C for 1 second or until 4.2 V"],
        rpt_steps=[
            "Charge at 1C for 1 second or until 4.2 V",
            "Discharge at 1C for 1 second or until 2.7 V",
            "Charge at C/18.5 for 1 second or until 4.2 V",
            "Discharge at C/18.5 for 1 second or until 2.7 V",
        ],
        rpt_extractors={
            "capacity_step_index": 1,
            "low_rate_discharge_step_index": 3,
            "low_rate_charge_step_index": 2,
            "include_resistance": False,
        },
    )

    summary, _, _ = CoupledDegradationSimulator(model_cfg, protocol_cfg).run()

    assert "r50_ohm" not in summary.columns
    assert "hppc_power_w" not in summary.columns


def test_protocol_uses_rpt_protocol_for_checkpoint_zero_by_default():
    rpt_steps = [
        "Charge at 0.1C for 1 second or until 4.2 V",
        "Discharge at 0.1C for 1 second or until 2.5 V",
    ]
    rpt_extractors = {
        "capacity_step_index": 1,
        "dcir_rest_step_index": 0,
        "dcir_pulse_step_index": 1,
        "hppc_pulse_step_index": 1,
        "low_rate_discharge_step_index": 1,
        "low_rate_charge_step_index": 0,
        "pulse_pairs": [],
    }

    protocol_cfg = ProtocolConfig(
        period="30 seconds",
        rpt_period="1 second",
        include_bol_rpt=True,
        rpt_steps=rpt_steps,
        rpt_extractors=rpt_extractors,
    )

    assert protocol_cfg.bol_steps == rpt_steps
    assert protocol_cfg.bol_extractors == rpt_extractors
    assert protocol_cfg.bol_period == "1 second"

def test_parse_protocol_mscc():
    cfg = {
        "type": "MSCC",
        "c_rates": [1.5, 1.0, 0.5],
        "soc_boundaries": [0.4, 0.7],
        "target_soc": 0.8,
        "max_voltage_v": 4.2,
        "cutoff_current": 0.05,
        "discharge_c_rate": 1.0,
        "min_voltage_v": 2.5
    }
    steps = parse_protocol(cfg)
    assert len(steps) == 5
    assert "Discharge at 1.0C until 2.5V" in steps[0]
    assert "Charge at 1.5C for 0.266667 hours or until 4.2V" in steps[1]
    assert "Charge at 1.0C for 0.300000 hours or until 4.2V" in steps[2]
    assert "Charge at 0.5C for 0.200000 hours or until 4.2V" in steps[3]
    assert "Hold at 4.2V until 0.05A" in steps[4]

def test_protocol_config_post_init_mscc():
    cfg = {
        "type": "MSCC",
        "c_rates": [1.5, 1.0, 0.5],
        "soc_boundaries": [0.4, 0.7],
        "target_soc": 0.8,
        "max_voltage_v": 4.2,
        "cutoff_current": 0.05,
        "discharge_c_rate": 1.0,
        "min_voltage_v": 2.5
    }
    protocol_cfg = ProtocolConfig(ageing_cycle_steps=cfg)
    assert len(protocol_cfg.ageing_cycle_steps) == 5
    assert "Discharge at 1.0C until 2.5V" in protocol_cfg.ageing_cycle_steps[0]

def test_default_ageing_steps_are_mscc():
    protocol = ProtocolConfig()
    steps = protocol.ageing_cycle_steps
    assert len(steps) == 5
    assert "Discharge at 1C" in steps[0]
    assert "Charge at 1.5C" in steps[1]
    assert "Hold at 4.2V" in steps[4]

def test_dqdv_smoothing():
    import pandas as pd
    from degradation.rpt_features import compute_dqdv_curve
    # Create mock trace data with added noise
    np.random.seed(42)
    volts = np.linspace(2.5, 4.2, 256)
    caps = np.linspace(0.0, 5.0, 256) + np.random.normal(0, 0.05, 256)
    trace_df = pd.DataFrame({
        "checkpoint": 1,
        "trace_role": "low_rate_discharge",
        "time_s": np.arange(256) * 30.0,
        "current_a": -0.5 * np.ones(256),
        "voltage_v": volts,
        "capacity_ah": caps,
    })
    features_raw = compute_dqdv_curve(trace_df, voltage_points=256, window_size=1)
    features_smooth = compute_dqdv_curve(trace_df, voltage_points=256, window_size=5)
    # Check that smoothing preserves shape but reduces the point-to-point variance (roughness)
    assert len(features_smooth.dq_dv) == len(features_raw.dq_dv)
    assert np.var(np.diff(features_smooth.dq_dv)) < np.var(np.diff(features_raw.dq_dv))

def test_protocol_config_50_cycles():
    protocol = ProtocolConfig()
    assert protocol.period == "30 seconds"
    assert protocol.cycles_per_checkpoint == 10
    assert protocol.n_checkpoints == 5


def test_throughput_targets_determine_checkpoint_cycle_counts():
    protocol = ProtocolConfig(
        cycles_per_checkpoint=10,
        n_checkpoints=2,
        ageing_cycle_steps=["Charge at 1C for 1 second"],
        rpt_steps=["Rest for 1 second"],
        checkpoint_throughput_targets_ah={0: 0.0, 1: 21.0, 2: 42.0},
        estimated_throughput_per_ageing_cycle_ah=10.0,
    )

    assert cycles_for_checkpoint(protocol, checkpoint=1, previous_checkpoint=0) == 3
    assert cycles_for_checkpoint(protocol, checkpoint=2, previous_checkpoint=1) == 3
    assert len(get_cycle_tuple(protocol, checkpoint=1)) == 4


def test_capacity_ah_starts_at_zero():
    model_cfg = DegradationModelConfig(
        parameter_set="OKane2023",
        var_pts={"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 10, "r_p": 10}
    )
    protocol_cfg = ProtocolConfig(
        cycles_per_checkpoint=1,
        n_checkpoints=1,
        ageing_cycle_steps=["Charge at 1C for 2 seconds"],
        rpt_steps=[
            "Rest for 1 second",
            "Discharge at 0.1C for 1 second",
        ],
        rpt_extractors={
            "capacity_step_index": 1,
            "dcir_rest_step_index": 1,
            "dcir_pulse_step_index": 1,
            "hppc_pulse_step_index": 1,
            "low_rate_discharge_step_index": 1,
            "low_rate_charge_step_index": 1,
            "pulse_pairs": [],
        }
    )
    sim = CoupledDegradationSimulator(model_config=model_cfg, protocol=protocol_cfg)
    _, traces, _ = sim.run()
    
    discharge_trace = traces[traces["trace_role"] == "low_rate_discharge"]
    assert len(discharge_trace) > 0
    assert float(discharge_trace["capacity_ah"].iloc[0]) == pytest.approx(0.0, abs=1e-6)


def test_pul_rpt_config():
    # Test initialization with use_pul_rpt=True
    protocol = ProtocolConfig(use_pul_rpt=True)
    assert protocol.period == "10 seconds"
    assert len(protocol.rpt_steps) == 187
    assert protocol.rpt_steps[0] == "Charge at 0.1C until 4.2 V"
    assert protocol.rpt_steps[2] == "Discharge at 0.1C until 2.5 V"
    assert protocol.rpt_steps[4] == "Charge at 0.1C until 4.2 V"
    assert protocol.rpt_steps[7] == "Discharge at 1C for 30 seconds"
    assert protocol.rpt_steps[8] == "Discharge at 1.1C for 10 seconds"
    assert protocol.rpt_steps[-2] == "Discharge at 1C for 30 seconds"
    assert protocol.rpt_steps[-1] == "Discharge at 0.5C for 10 seconds"
    assert "pulse_pairs" in protocol.rpt_extractors
    assert len(protocol.rpt_extractors["pulse_pairs"]) == 90
    assert protocol.rpt_extractors["pulse_pairs"][0]["label"] == "pul01_1.1C"
    assert protocol.rpt_extractors["pulse_pairs"][0]["baseline_step_index"] == 7
    assert protocol.rpt_extractors["pulse_pairs"][0]["pulse_step_index"] == 8
    assert protocol.rpt_extractors["pulse_pairs"][-1]["label"] == "pul15_0.5C"
    assert protocol.rpt_extractors["pulse_pairs"][-1]["baseline_step_index"] == 185
    assert protocol.rpt_extractors["pulse_pairs"][-1]["pulse_step_index"] == 186


def test_rpt_config_files_load_short_and_long_protocols():
    short_protocol = ProtocolConfig(rpt_config="short")
    assert short_protocol.ageing_period == "30 seconds"
    assert short_protocol.rpt_period == "30 seconds"
    assert short_protocol.rpt_steps == [
        "Charge at 1C for 3 hours or until 4.2 V",
        "Discharge at 1C for 3 hours or until 2.7 V",
        "Charge at C/18.5 for 24 hours or until 4.2 V",
        "Discharge at C/18.5 for 24 hours or until 2.7 V",
    ]
    assert short_protocol.rpt_extractors.get("pulse_pairs", []) == []
    assert short_protocol.rpt_extractors["capacity_step_index"] == 1
    assert short_protocol.rpt_extractors["low_rate_discharge_step_index"] == 3
    assert short_protocol.rpt_extractors["low_rate_charge_step_index"] == 2
    assert short_protocol.rpt_extractors["include_resistance"] is False
    assert "dcir_measure_step_index" not in short_protocol.rpt_extractors
    assert "power_step_index" not in short_protocol.rpt_extractors
    assert "fixed_r50_ohm" not in short_protocol.rpt_extractors

    long_protocol = ProtocolConfig(rpt_config="long")
    assert long_protocol.ageing_period == "30 seconds"
    assert long_protocol.rpt_period == "30 seconds"
    assert long_protocol.rpt_steps == short_protocol.rpt_steps
    assert long_protocol.rpt_extractors.get("pulse_pairs", []) == []
    assert long_protocol.rpt_extractors["include_resistance"] is False
    assert "dcir_measure_step_index" not in long_protocol.rpt_extractors
    assert "power_step_index" not in long_protocol.rpt_extractors
    assert "fixed_r50_ohm" not in long_protocol.rpt_extractors


def test_average_pul_dcir_uses_mean_voltage_and_current_delta():
    baseline = FakeStep(voltage=[4.00, 4.00, 4.00], current=[-5.0, -5.0, -5.0])
    pulse = FakeStep(voltage=[3.95, 3.95], current=[-5.5, -5.5])

    dcir = compute_average_dcir_from_steps(baseline, pulse, label="pul01_1.1C")

    assert dcir == pytest.approx(0.05 / 0.5)


def test_pulse_dcir_summary_uses_middle_pulse(tmp_path):
    model_cfg = DegradationModelConfig(
        parameter_set="OKane2023",
        var_pts={"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 10, "r_p": 10}
    )
    protocol_cfg = ProtocolConfig(
        cycles_per_checkpoint=1,
        n_checkpoints=1,
        ageing_cycle_steps=["Charge at 1C for 2 seconds"],
        rpt_steps=[
            "Rest for 1 second",
            "Discharge at 1C for 1 second",
            "Discharge at 1.1C for 1 second",
            "Discharge at 1C for 1 second",
            "Discharge at 0.9C for 1 second",
        ],
        rpt_extractors={
            "capacity_step_index": 1,
            "dcir_rest_step_index": 0,
            "dcir_pulse_step_index": 2,
            "hppc_pulse_step_index": 2,
            "low_rate_discharge_step_index": 1,
            "low_rate_charge_step_index": 1,
            "dcir_pulse_pair_index": 1,
            "pulse_pairs": [
                {
                    "label": "first",
                    "baseline_step_index": 1,
                    "pulse_step_index": 2,
                },
                {
                    "label": "middle",
                    "baseline_step_index": 3,
                    "pulse_step_index": 4,
                },
            ],
        }
    )

    sim = CoupledDegradationSimulator(model_config=model_cfg, protocol=protocol_cfg)
    summary, _, _ = sim.run()

    row = summary.iloc[0]
    assert row["r50_ohm"] == pytest.approx(row["dcir_middle_ohm"])
    assert "dcir_mean_ohm" in summary.columns


def test_average_pul_dcir_fails_on_invalid_pulse():
    baseline = FakeStep(voltage=[4.00, 3.99], current=[-5.0, -5.0])
    pulse = FakeStep(voltage=[3.99], current=[-5.0])

    with pytest.raises(RuntimeError, match="pul01_1.1C.*current difference"):
        compute_average_dcir_from_steps(baseline, pulse, label="pul01_1.1C")


def test_average_pul_dcir_skips_empty_pulse():
    baseline = FakeStep(voltage=[4.00, 4.00], current=[-5.0, -5.0])
    pulse = EmptySolution()

    dcir = compute_average_dcir_from_steps_or_none(baseline, pulse, label="pul15_1.1C")

    assert dcir is None


def test_pul_dcir_collection_stops_at_empty_pulse_and_keeps_last_valid():
    steps = [
        FakeStep(voltage=[4.00, 4.00], current=[-5.0, -5.0]),
        FakeStep(voltage=[3.95, 3.95], current=[-5.5, -5.5]),
        FakeStep(voltage=[3.90, 3.90], current=[-5.0, -5.0]),
        EmptySolution(),
        FakeStep(voltage=[3.80, 3.80], current=[-5.0, -5.0]),
        FakeStep(voltage=[3.60, 3.60], current=[-6.5, -6.5]),
    ]
    pulse_pairs = [
        {"label": "pul01", "baseline_step_index": 0, "pulse_step_index": 1},
        {"label": "pul02", "baseline_step_index": 2, "pulse_step_index": 3},
        {"label": "pul03", "baseline_step_index": 4, "pulse_step_index": 5},
    ]

    result = collect_pul_dcir_until_invalid(steps, rpt_offset=0, pulse_pairs=pulse_pairs)

    assert result.stopped_early is True
    assert result.stop_label == "pul02"
    assert result.values == pytest.approx([0.1])
    assert result.last_valid == pytest.approx(0.1)
    assert "pul03" not in result.row_updates


def test_pul_rpt_run():
    model_cfg = DegradationModelConfig(
        parameter_set="OKane2023",
        var_pts={"x_n": 3, "x_s": 3, "x_p": 3, "r_n": 10, "r_p": 10}
    )
    protocol_cfg = ProtocolConfig(
        cycles_per_checkpoint=1,
        n_checkpoints=1,
        ageing_cycle_steps=["Charge at 1C for 2 seconds"],
        rpt_steps=[
            "Rest for 1 second",
            "Discharge at 1C for 1 second",
            "Discharge at 1.1C for 1 second",
            "Discharge at 1C for 1 second",
            "Discharge at 0.9C for 1 second",
        ],
        rpt_extractors={
            "capacity_step_index": 1,
            "dcir_rest_step_index": 0,
            "dcir_pulse_step_index": 2,
            "hppc_pulse_step_index": 2,
            "low_rate_discharge_step_index": 1,
            "low_rate_charge_step_index": 1,
            "pulse_pairs": [
                {
                    "label": "0.1C",
                    "rest_step_index": 1,
                    "discharge_pulse_step_index": 2,
                    "charge_pulse_step_index": 4,
                }
            ],
        }
    )
    
    sim = CoupledDegradationSimulator(model_config=model_cfg, protocol=protocol_cfg)
    summary, traces, features = sim.run()
    
    assert len(summary) == 1
    assert "dcir_0.1C_ohm" in summary.columns
    # Check that dcir calculation is correct based on the new formula:
    # v_before at end of step 1, v_after is min of step 2, divided by di = abs(i_before - i_after) = 0.1C = 0.5A
    assert summary.iloc[0]["dcir_0.1C_ohm"] > 0

    print("\n--- Degradation Loss Metrics ---")
    row = summary.iloc[0]
    metrics = [
        "lli_pct", "lam_ne_pct", "lam_pe_pct",
        "loss_of_capacity_to_negative_sei_ah",
        "loss_of_capacity_to_negative_sei_on_cracks_ah",
        "loss_of_capacity_to_negative_lithium_plating_ah"
    ]
    for m in metrics:
        if m in row:
            print(f"  {m}: {row[m]:.6e}")
    print("--------------------------------")
