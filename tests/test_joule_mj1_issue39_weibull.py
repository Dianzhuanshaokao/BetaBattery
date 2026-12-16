from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from cccv_simulation.issue39_weibull import (
    DamageHistory,
    DisconnectionLedger,
    DoubleCountingError,
    WeibullModelError,
    audit_damage_histories,
    conditional_disconnection_increment,
    evaluate_whole_cell_holdout,
    fit_shared_dc,
    history_from_records,
    predict_knee_cycle,
    survival_product,
    weibull_disconnected_fraction,
)


def test_damage_history_audit_nonnegative_and_gap_detection() -> None:
    good = history_from_records(
        54,
        [{"cycle": 1, "delta_damage": 0.1}, {"cycle": 2, "delta_damage": 0.2}],
        reference_scale=1.0,
    )
    gap = history_from_records(
        81,
        [{"cycle": 1, "delta_damage": 0.0}, {"cycle": 4, "delta_damage": 0.3}],
        reference_scale=2.0,
    )
    audit = audit_damage_histories({54: good, 81: gap}, required_cells=[54, 81, 55])
    assert audit["all_nonnegative"] is True
    assert audit["cells_with_history_gaps"] == [81]
    assert audit["cells_missing"] == [55]
    assert audit["cells"]["54"]["normalized_total_damage"] == pytest.approx(0.3)
    assert audit["cells"]["81"]["cycle_gaps"] == [{"from_cycle": 1, "to_cycle": 4, "gap": 2}]
    with pytest.raises(WeibullModelError):
        history_from_records(54, [{"cycle": 1, "delta_damage": -0.1}], reference_scale=1.0)
    with pytest.raises(WeibullModelError):
        history_from_records(54, [{"cycle": 1, "delta_damage": 0.1}], reference_scale=0.0)
    with pytest.raises(WeibullModelError):
        history_from_records(
            54,
            [{"cycle": 1, "delta_damage": 0.1}, {"cycle": 1, "delta_damage": 0.1}],
            reference_scale=1.0,
        )


def test_weibull_fraction_zero_damage_monotone_and_bounds() -> None:
    zero = weibull_disconnected_fraction(0.0, dc=2.0, m=2.0, phi_max=0.1)
    assert float(zero) == 0.0
    damage = np.array([0.0, 0.5, 1.0, 2.0, 1e6])
    phi = weibull_disconnected_fraction(damage, dc=2.0, m=2.0, phi_max=0.1)
    assert np.all(np.diff(phi) >= 0.0)
    assert phi[0] == 0.0
    assert phi[-1] <= 0.1 + 1e-15
    with pytest.raises(WeibullModelError):
        weibull_disconnected_fraction(-1.0, dc=2.0, m=2.0, phi_max=0.1)
    with pytest.raises(WeibullModelError):
        weibull_disconnected_fraction(1.0, dc=0.0, m=2.0, phi_max=0.1)
    with pytest.raises(WeibullModelError):
        weibull_disconnected_fraction(1.0, dc=2.0, m=0.0, phi_max=0.1)
    with pytest.raises(WeibullModelError):
        weibull_disconnected_fraction(1.0, dc=2.0, m=2.0, phi_max=1.0)


def test_conditional_q_survival_product_and_zero_damage_ledger() -> None:
    phi = weibull_disconnected_fraction(
        np.array([0.0, 0.2, 0.7, 1.5]), dc=2.0, m=2.0, phi_max=0.1
    )
    q = conditional_disconnection_increment(phi[:-1], phi[1:])
    assert np.all(q >= 0.0) and np.all(q <= 1.0)
    assert np.isclose(survival_product(q), 1.0 - phi[-1])
    assert conditional_disconnection_increment(0.0, 0.0) == 0.0
    with pytest.raises(WeibullModelError):
        conditional_disconnection_increment(0.2, 0.1)
    with pytest.raises(WeibullModelError):
        conditional_disconnection_increment(1.0, 1.0)

    ledger = DisconnectionLedger(reference_active_mol=10.0, connected_mol=10.0, disconnected_mol=0.0)
    unchanged = ledger.apply_phi_step(phi[0], phi[0])
    assert unchanged["removed_mol"] == 0.0
    assert ledger.connected_mol == 10.0
    # Sequential conditional updates preserve exactly 10*(1-phi_final).
    for previous, nxt in zip(phi[:-1], phi[1:]):
        ledger.apply_phi_step(float(previous), float(nxt))
    assert np.isclose(ledger.connected_mol, 10.0 * (1.0 - phi[-1]))
    assert np.isclose(ledger.disconnected_mol, 10.0 * phi[-1])
    assert np.isclose(ledger.connected_mol + ledger.disconnected_mol, 10.0)


def test_double_counting_is_rejected_and_total_is_conserved() -> None:
    ledger = DisconnectionLedger(reference_active_mol=10.0, connected_mol=10.0, disconnected_mol=0.0)
    with pytest.raises(DoubleCountingError):
        ledger.apply_q(0.1, mechanical_lam_channel_replaced=False)
    with pytest.raises(DoubleCountingError):
        ledger.apply_q(0.1, mechanical_lam_channel_replaced=True, separate_lam_loss_mol=1e-6)
    out = ledger.apply_phi_step(0.0, 0.05, mechanical_lam_channel_replaced=True)
    assert out["removed_mol"] == pytest.approx(0.5)
    assert ledger.connected_mol == pytest.approx(9.5)
    assert ledger.disconnected_mol == pytest.approx(0.5)
    assert ledger.connected_mol + ledger.disconnected_mol == pytest.approx(10.0)
    with pytest.raises(WeibullModelError):
        ledger.apply_q(1.2, mechanical_lam_channel_replaced=True)


def _synthetic_history(cell_id: int, increment: float, cycles: int = 30, scale: float = 1.0) -> DamageHistory:
    return history_from_records(
        cell_id,
        [{"cycle": c, "delta_damage": increment} for c in range(1, cycles + 1)],
        reference_scale=scale,
    )


def test_shared_dc_fit_and_whole_cell_holdout_no_future_leakage() -> None:
    # Choose m=2, phi_max=0.1, threshold_fraction=0.5, true Dc=2.0.
    # Knee threshold damage D* = Dc * (-ln(0.5))^(1/m).
    threshold_fraction = 0.5
    phi_max = 0.1
    m = 2.0
    dc_true = 2.0
    d_star = dc_true * (-math.log(1.0 - threshold_fraction)) ** (1.0 / m)
    # Cell1 reaches D* at cycle 10; cell2 at cycle 5.
    hist1 = _synthetic_history(1, (d_star * 1.001) / 10.0, cycles=25)
    hist2 = _synthetic_history(2, (d_star * 1.001) / 5.0, cycles=25)
    # Holdout cell3 (observed knee around cycle 8) and cell4 (no observed knee).
    hist3 = _synthetic_history(3, (d_star * 1.001) / 8.0, cycles=25)
    hist4 = _synthetic_history(4, 0.01, cycles=25, scale=1.0)
    histories = {1: hist1, 2: hist2, 3: hist3, 4: hist4}
    observed = {1: 10.0, 2: 5.0, 3: 8.0, 4: None}
    fit = fit_shared_dc(
        histories,
        observed,
        train_cells=[1, 2],
        m=m,
        phi_max=phi_max,
        threshold_fraction=threshold_fraction,
    )
    assert fit["dc"] == pytest.approx(dc_true, rel=0.01)
    # Holdout labels cannot affect the fit.
    observed_alt = {1: 10.0, 2: 5.0, 3: 999.0, 4: 1.0}
    fit_alt = fit_shared_dc(
        histories,
        observed_alt,
        train_cells=[1, 2],
        m=m,
        phi_max=phi_max,
        threshold_fraction=threshold_fraction,
    )
    assert fit_alt["dc"] == fit["dc"]
    eval_result = evaluate_whole_cell_holdout(
        histories,
        observed,
        train_cells=[1, 2],
        holdout_cells=[3, 4],
        m=m,
        phi_max=phi_max,
        threshold_fraction=threshold_fraction,
        baseline_predictions={3: 9.0, 4: None},
    )
    assert eval_result["fit"]["dc"] == fit["dc"]
    assert eval_result["holdout"]["misses"] == []
    assert eval_result["holdout"]["false_positives"] == []
    assert eval_result["holdout"]["true_negatives"] == [4]
    assert eval_result["holdout"]["mean_signed_error_cycles"] == pytest.approx(0.0, abs=1.0)
    assert eval_result["baseline_holdout"]["mean_signed_error_cycles"] == pytest.approx(1.0)
    # Overlap between train and holdout is rejected.
    with pytest.raises(WeibullModelError):
        evaluate_whole_cell_holdout(
            histories,
            observed,
            train_cells=[1, 2],
            holdout_cells=[2, 3],
            m=m,
            phi_max=phi_max,
            threshold_fraction=threshold_fraction,
        )
    # Future increments after the predicted crossing do not change prediction or fit.
    predicted = predict_knee_cycle(
        hist3,
        dc=fit["dc"],
        m=m,
        phi_max=phi_max,
        threshold_fraction=threshold_fraction,
    )
    assert predicted is not None
    cycle, damage = hist3.cumulative_damage()
    delta = list(hist3.delta_damage)
    for i, c in enumerate(hist3.end_cycles):
        if c > predicted:
            delta[i] *= 1000.0
    perturbed = DamageHistory(
        cell_id=3,
        start_cycle=hist3.start_cycle,
        end_cycles=hist3.end_cycles,
        delta_damage=tuple(delta),
        reference_scale=hist3.reference_scale,
    )
    predicted_perturbed = predict_knee_cycle(
        perturbed,
        dc=fit["dc"],
        m=m,
        phi_max=phi_max,
        threshold_fraction=threshold_fraction,
    )
    assert predicted_perturbed == predicted
    assert hist3.truncated(int(predicted)).delta_damage == hist3.truncated(int(predicted)).delta_damage


def test_holdout_false_positive_and_miss_accounting() -> None:
    # Build histories where holdout cell10 has a crossing but observed None (false positive),
    # and holdout cell11 has tiny damage but observed knee (miss).
    histories = {
        1: _synthetic_history(1, 0.2, cycles=20),
        2: _synthetic_history(2, 0.1, cycles=20),
        10: _synthetic_history(10, 0.2, cycles=20),
        11: _synthetic_history(11, 0.001, cycles=20),
    }
    observed = {1: 10.0, 2: 20.0, 10: None, 11: 5.0}
    result = evaluate_whole_cell_holdout(
        histories,
        observed,
        train_cells=[1, 2],
        holdout_cells=[10, 11],
        m=2.0,
        phi_max=0.1,
        threshold_fraction=0.5,
        horizon_cycle=20,
    )
    assert result["holdout"]["false_positives"] == [10]
    assert result["holdout"]["misses"] == [11]
    assert result["holdout"]["false_positive_rate"] == 1.0
    assert result["holdout"]["miss_rate"] == 1.0


def test_mechanical_lam_driver_extraction_and_quantiles(tmp_path):
    from cccv_simulation.issue39_weibull_trajectory import (
        damage_quantile_cycles,
        extract_mechanical_lam_history,
    )

    initial = 1.0e-9
    for cycle, increment in ((101, 1.0e-10), (102, 2.0e-10), (103, 1.0e-10)):
        total = initial + increment if cycle == 101 else previous_total + increment
        previous_total = total
        (tmp_path / f"cycle_{cycle:04d}.json").write_text(
            json.dumps(
                {
                    "branch_lam_mol": [0.8 * total, 0.2 * total],
                    "arm": {
                        "name": "u0_uniform_k0",
                        "weights": [0.8, 0.2],
                        "lam_values_mol_per_s": [2.0e-9, 2.0e-9],
                    },
                    "current_fractions": [0.8, 0.2],
                    "model_time_s": 1.0,
                }
            ),
            encoding="utf-8",
        )
    history, meta = extract_mechanical_lam_history(
        tmp_path,
        cell_id=54,
        initial_lam_mol=initial,
        start_cycle=100,
        reference_scale=1.0,
    )
    assert meta["arm"] == "u0_uniform_k0"
    assert meta["n_snapshots"] == 3
    assert meta["raw_actual_lam_loss_sum_mol"] == pytest.approx(4.0e-10)
    assert meta["fixed_reference_exposure_sum_mol_s"] == pytest.approx(0.2)
    assert history.delta_damage == pytest.approx((0.05, 0.10, 0.05))
    cycles, damage = history.cumulative_damage()
    assert cycles.tolist() == [100.0, 101.0, 102.0, 103.0]
    assert damage.tolist() == pytest.approx([0.0, 0.05, 0.15, 0.20])
    quantiles = damage_quantile_cycles(history)
    assert quantiles["0.25"] == 101.0
    assert quantiles["0.5"] == 102.0
    assert quantiles["0.75"] == 103.0


def test_mechanical_lam_driver_rejects_decreasing_increment(tmp_path):
    from cccv_simulation.issue39_weibull import WeibullModelError
    from cccv_simulation.issue39_weibull_trajectory import extract_mechanical_lam_history

    arm = {"name": "u0_uniform_k0", "weights": [1.0], "lam_values_mol_per_s": [1.0e-8]}
    (tmp_path / "cycle_0101.json").write_text(
        json.dumps({"branch_lam_mol": [1.0e-9], "arm": arm, "current_fractions": [1.0]}),
        encoding="utf-8",
    )
    (tmp_path / "cycle_0102.json").write_text(
        json.dumps({"branch_lam_mol": [0.9e-9], "arm": arm, "current_fractions": [1.0]}),
        encoding="utf-8",
    )
    with pytest.raises(WeibullModelError):
        extract_mechanical_lam_history(
            tmp_path, cell_id=54, initial_lam_mol=0.5e-9, start_cycle=100
        )


def test_fixed_k_exposure_converts_variable_branch_lam_rates(tmp_path):
    from cccv_simulation.issue39_weibull_trajectory import extract_mechanical_lam_history

    # Twin branches with k_B/k_A=3; raw branch losses are k-weighted damage.
    arm = {
        "name": "t3_twin_lambda3",
        "weights": [0.8, 0.2],
        "lam_values_mol_per_s": [1.0e-9, 3.0e-9],
    }
    initial = 0.0
    (tmp_path / "cycle_0101.json").write_text(
        json.dumps({
            "branch_lam_mol": [8.0e-11, 6.0e-11],
            "arm": arm,
            "current_fractions": [0.8, 0.2],
        }),
        encoding="utf-8",
    )
    history, meta = extract_mechanical_lam_history(
        tmp_path, cell_id=55, initial_lam_mol=initial, start_cycle=100
    )
    expected = 8.0e-11 / 1.0e-9 + 6.0e-11 / 3.0e-9
    assert history.delta_damage == pytest.approx((expected,))
    assert meta["raw_actual_lam_loss_sum_mol"] == pytest.approx(1.4e-10)
    assert meta["fixed_reference_exposure_sum_mol_s"] == pytest.approx(expected)
    assert meta["weights_not_reapplied_to_area"] is True


def test_clean7d_early_synthetic_recovery_and_guards():
    from cccv_simulation.issue39_clean7d_early import (
        Clean7DEarlyError,
        build_frozen_early_contract,
        synthetic_recovery_suite,
        validate_early_observations,
    )

    contract = build_frozen_early_contract(project_root=Path(__file__).resolve().parents[1])
    assert contract["frozen_groups"]["train_pilot"] == [55, 71, 54]
    assert contract["authorization_audit"]["formal_7d_calibration_allowed"] is False
    suite = synthetic_recovery_suite(contract)
    assert suite["all_passed"] is True
    assert suite["identifiable_case"]["identify_rank"] == 2
    assert suite["rank_deficient_case"]["identify_rank"] == 1
    assert suite["guards"]["future_cycle_rejected"] is True
    assert suite["guards"]["unauthorized_holdout_rejected"] is True
    assert suite["guards"]["sealed_cell_rejected"] is True
    # Direct future-cycle rejection.
    with pytest.raises(Clean7DEarlyError, match="future cycle"):
        validate_early_observations(
            [{"cell_id": 55, "role": "train", "cycle": 201, "channel": "early_1c_capacity_cycle", "value": 3.1}],
            contract,
            training_cells=[55, 71, 54],
        )
