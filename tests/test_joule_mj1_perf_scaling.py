from __future__ import annotations

import json
import math
from pathlib import Path
import platform
import tempfile
import unittest
from unittest import mock

from scripts import joule_mj1_perf_scaling as scaling


def _steps(offset: float = 0.0) -> list[dict]:
    return [
        {
            "phase": phase,
            "event_completed": True,
            "direction": "discharge" if phase.startswith("discharge") else "charge",
            "actual_termination": f"termination:{phase}",
            "start_time_s": offset + index * 10.0,
            "end_time_s": offset + (index + 1) * 10.0,
            "discharge_capacity_change_ah": 0.1 if phase.startswith("discharge") else 0.0,
        }
        for index, phase in enumerate(scaling.EVENT_ORDER)
    ]


def _audit() -> list[dict]:
    return [
        {
            "step_index": index,
            "phase": phase,
            "run_key": f"event-{index}",
            "negative_jtot_atol_a_m2": 1e-10,
            "cv_current_atol_values": [1e-12] if "CV" in phase else [],
            "applied_before_solver_setup": True,
        }
        for index, phase in enumerate(scaling.EVENT_ORDER)
    ]


def _payload(cell_id: int, action_id: str, *, shift: float = 0.0) -> dict:
    cycles = []
    for cycle_number in range(201, 211):
        steps = _steps(shift)
        values = {
            "net_discharge_capacity_ah": 0.2 + shift,
            "cumulative_model_time_s": float(cycle_number * 100 + shift),
            "whole_cell_lithium_balance_residual_mol": 1e-14,
            "physical_pore_volume_conservation_residual_m3": 1e-17,
        }
        cycles.append(
            {
                "cycle_number": cycle_number,
                "action": action_id,
                "status": "completed",
                "accepted_for_continuation": True,
                "event_order": list(scaling.EVENT_ORDER),
                "termination_reasons": [step["actual_termination"] for step in steps],
                "step_count": 6,
                "steps": steps,
                **values,
                "boundary_accepted": True,
                "handoff_accepted": True,
                "tolerance_audit": _audit(),
                "float64_bits": {key: scaling._bits_for_float(value) for key, value in values.items()},
            }
        )
    native_values = [1.25, -2.5, 0.0]
    return {
        "schema_version": 1,
        "trajectory_id": f"cell_{cell_id}_{action_id}",
        "cell_id": cell_id,
        "action_id": action_id,
        "valid": True,
        "cycles_requested": 10,
        "cycles_completed": 10,
        "cycle_records": cycles,
        "native_state": {
            "values": native_values,
            "bits": [scaling._bits_for_float(value) for value in native_values],
            "layout": {
                "variable_names": ["a", "b"],
                "slices": [[[0, 2]], [[2, 3]]],
                "shapes": [[2], [1]],
                "dtype": "float64",
                "length": 3,
            },
        },
        "vmhwm_mib": 12.0,
    }


def _cpu_binding(cpu: int, *, node: str | None = None, core: int | None = None) -> dict:
    physical_core = cpu // 2 if core is None else core
    return {
        "single_cpu_affinity_verified": True,
        "cpu_affinity": [cpu],
        "logical_cpu": cpu,
        "physical_package_id": 0,
        "core_id": physical_core,
        "physical_core_key": [0, physical_core],
        "threads_per_core": 2,
        "node_name": node or platform.node(),
    }


def _fake_node_topology(logical_cpu_count: int = 32) -> dict:
    allocated = list(range(logical_cpu_count))
    per_cpu = []
    for cpu in allocated:
        core = cpu // 2
        siblings = [2 * core, 2 * core + 1]
        per_cpu.append(
            {
                "logical_cpu": cpu,
                "physical_package_id": 0,
                "core_id": core,
                "physical_core_key": [0, core],
                "threads_per_core": 2,
                "smt_siblings_all_logical_cpus": siblings,
            }
        )
    physical = {tuple(item["physical_core_key"]) for item in per_cpu}
    return {
        "node_name": platform.node(),
        "allocated_logical_cpus": allocated,
        "allocated_logical_cpu_count": len(allocated),
        "per_cpu_topology": per_cpu,
        "distinct_allocated_physical_core_count": len(physical),
        "threads_per_core": {str(item["logical_cpu"]): 2 for item in per_cpu},
    }


class ScalingHarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory(prefix="perf-scaling-test-")
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _fake_results_root(self) -> Path:
        root = self.root / "results"
        for cell_id, pair in scaling.canonical_checkpoint_paths(root).items():
            pair["json"].parent.mkdir(parents=True, exist_ok=True)
            pair["json"].write_text("{}\n", encoding="utf-8")
            pair["pickle"].write_bytes(b"fake sidecar for path-only tests")
        return root

    def test_canonical_checkpoint_allowlist_and_json_rejection(self) -> None:
        root = self._fake_results_root()
        allowed = scaling.canonical_checkpoint_paths(root)[8]
        resolved = scaling.validate_checkpoint_paths(allowed["json"], root, 8)
        self.assertEqual(resolved["json"], allowed["json"].resolve())
        self.assertEqual(resolved["pickle"], allowed["pickle"].resolve())

        foreign = self.root / "sealed" / "cell_999" / "endpoint_checkpoint.json"
        foreign.parent.mkdir(parents=True)
        foreign.write_text("{}", encoding="utf-8")
        (foreign.parent / "native_state.pkl").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "canonical allowlisted"):
            scaling.validate_checkpoint_paths(foreign, root, 8)
        with self.assertRaisesRegex(ValueError, "development allowlist"):
            scaling.validate_checkpoint_paths(allowed["json"], root, 999)

    def test_round3_contract_and_run_rank_cli_binding_arguments(self) -> None:
        self.assertEqual(scaling.CONTRACT_DIGEST, "fnv1a64-utf16:e1c5ca5798dded7b")
        self.assertEqual(scaling.LEDGER_ROUND, 3)
        args = scaling._parse_args(
            [
                "--run-rank",
                "--phase-name",
                "optimized_p2",
                "--concurrency",
                "2",
                "--rank",
                "1",
                "--pin-cpu",
                "17",
            ]
        )
        self.assertEqual(args.rank, 1)
        self.assertEqual(args.pin_cpu, 17)

    def test_pickle_sidecar_canonical_resolution_rejects_symlink(self) -> None:
        root = self._fake_results_root()
        allowed = scaling.canonical_checkpoint_paths(root)[8]
        sidecar = allowed["pickle"]
        sidecar.unlink()
        target = self.root / "sealed" / "native_state.pkl"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"sealed")
        sidecar.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "symlinks"):
            scaling.validate_checkpoint_paths(allowed["json"], root, 8)

    def test_split_membership_and_fixed_trajectory_order(self) -> None:
        split = scaling._split_membership(self.root)
        self.assertTrue(split["development_membership_verified"])
        self.assertTrue(split["validation_disjoint"])
        trajectories = scaling.canonical_trajectories()
        self.assertEqual(len(trajectories), 16)
        self.assertEqual(
            [(item["cell_id"], item["action_id"]) for item in trajectories],
            [(cell, action) for cell in (8, 33, 47, 60) for action in ("M", "D", "H", "A5")],
        )

    def test_static_round_robin_assignments_cover_each_index_once(self) -> None:
        for concurrency in scaling.CONCURRENCY_LEVELS:
            assignments = [
                scaling.static_round_robin_indices(rank, concurrency)
                for rank in range(concurrency)
            ]
            combined = [index for row in assignments for index in row]
            self.assertEqual(sorted(combined), list(range(16)))
            self.assertEqual(len(combined), len(set(combined)))
            for rank, row in enumerate(assignments):
                self.assertEqual(row, list(range(rank, 16, concurrency)))
        with self.assertRaises(ValueError):
            scaling.static_round_robin_indices(1, 1)

    def test_single_cpu_affinity_and_distinct_physical_core_gate(self) -> None:
        with mock.patch.object(scaling.os, "sched_getaffinity", return_value={4, 5}):
            with self.assertRaisesRegex(RuntimeError, "single-CPU affinity"):
                scaling.verify_single_cpu_affinity()
        with (
            mock.patch.object(scaling.os, "sched_getaffinity", return_value={4}),
            mock.patch.object(scaling, "read_cpu_topology", return_value={
                "logical_cpu": 4,
                "physical_package_id": 1,
                "core_id": 2,
                "physical_core_key": [1, 2],
                "threads_per_core": 2,
            }),
        ):
            binding = scaling.verify_single_cpu_affinity()
        self.assertTrue(binding["single_cpu_affinity_verified"])
        self.assertEqual(binding["physical_core_key"], [1, 2])
        with (
            mock.patch.object(scaling.os, "sched_getaffinity", side_effect=[{4, 5}, {4}]),
            mock.patch.object(scaling.os, "sched_setaffinity") as set_affinity,
            mock.patch.object(scaling, "read_cpu_topology", return_value={
                "logical_cpu": 4,
                "physical_package_id": 1,
                "core_id": 2,
                "physical_core_key": [1, 2],
                "threads_per_core": 2,
            }),
        ):
            pinned = scaling.verify_single_cpu_affinity(4)
        set_affinity.assert_called_once_with(0, {4})
        self.assertEqual(pinned["cpu_affinity"], [4])
        with (
            mock.patch.object(scaling.os, "sched_getaffinity", side_effect=[{4, 5}, {5}]),
            mock.patch.object(scaling.os, "sched_setaffinity"),
        ):
            with self.assertRaisesRegex(RuntimeError, "was not enforced"):
                scaling.verify_single_cpu_affinity(4)
        expected = [
            {
                "logical_cpu": 2 * rank,
                "physical_core_key": [0, rank],
            }
            for rank in range(16)
        ]
        ranks = [
            {"rank": rank, **_cpu_binding(2 * rank, node="node-a", core=rank)}
            for rank in range(4)
        ]
        trajectories = []
        attempts = []
        for item in scaling.canonical_trajectories():
            rank = item["index"] % 4
            binding = _cpu_binding(2 * rank, node="node-a", core=rank)
            trajectories.append(
                {
                    **item,
                    "payload": {"cpu_binding": binding},
                }
            )
            attempts.append({"trajectory_id": item["trajectory_id"], "cpu_binding": binding})
        self.assertEqual(
            scaling.verify_phase_bindings(ranks, 4, "node-a", expected, trajectories, attempts),
            (True, []),
        )
        duplicate = [dict(item) for item in ranks]
        duplicate[-1]["physical_core_key"] = [0, 2]
        ok, errors = scaling.verify_phase_bindings(
            duplicate, 4, "node-a", expected, trajectories, attempts
        )
        self.assertFalse(ok)
        self.assertTrue(any("distinct physical cores" in error for error in errors))
        wide = [dict(item) for item in ranks]
        wide[0]["cpu_affinity"] = [0, 8]
        ok, errors = scaling.verify_phase_bindings(
            wide, 4, "node-a", expected, trajectories, attempts
        )
        self.assertFalse(ok)
        self.assertTrue(any("CPU affinity" in error for error in errors))
        with mock.patch.object(scaling, "read_cpu_topology", side_effect=lambda cpu: {
            "logical_cpu": cpu,
            "physical_package_id": 0,
            "core_id": cpu,
            "physical_core_key": [0, cpu],
            "threads_per_core": 2,
            "smt_siblings_all_logical_cpus": [cpu],
        }):
            topology = scaling.build_node_topology([4, 7])
        self.assertEqual(topology["allocated_logical_cpus"], [4, 7])
        self.assertEqual(topology["distinct_allocated_physical_core_count"], 2)
        self.assertEqual(topology["threads_per_core"], {"4": 2, "7": 2})

    def test_smt2_selection_deduplicates_logical_siblings_and_records_scope(self) -> None:
        topology = _fake_node_topology(32)
        selected = scaling.select_distinct_physical_core_cpus(topology)
        self.assertEqual(selected["selected_physical_core_cpus"], list(range(0, 32, 2)))
        self.assertEqual(len(selected["selected_physical_cores"]), 16)
        self.assertEqual(
            selected["selected_physical_cores"][0]["smt_siblings_all_logical_cpus"],
            [0, 1],
        )
        self.assertEqual(
            selected["selected_physical_cores"][0]["smt_siblings_in_allocation"],
            [0, 1],
        )
        self.assertTrue(selected["selected_physical_cores"][0]["has_smt_sibling_in_allocation"])
        self.assertEqual(
            selected["no_smt_contention_scope"],
            "concurrent ranks within this job only",
        )

    def test_phase_bindings_reject_child_wrong_cpu_wrong_core_and_missing_binding(self) -> None:
        concurrency = 2
        planned = [
            {"logical_cpu": 2 * rank, "physical_core_key": [0, rank]}
            for rank in range(16)
        ]
        ranks = [
            {"rank": rank, **_cpu_binding(2 * rank, node="node-a", core=rank)}
            for rank in range(concurrency)
        ]
        trajectories = []
        attempts = []
        for item in scaling.canonical_trajectories():
            rank = item["index"] % concurrency
            binding = _cpu_binding(2 * rank, node="node-a", core=rank)
            trajectories.append({**item, "payload": {"cpu_binding": binding}})
            attempts.append({"trajectory_id": item["trajectory_id"], "cpu_binding": binding})

        def verify() -> tuple[bool, list[str]]:
            return scaling.verify_phase_bindings(
                ranks, concurrency, "node-a", planned, trajectories, attempts
            )

        self.assertTrue(verify()[0])
        trajectories[0]["payload"]["cpu_binding"] = _cpu_binding(1, node="node-a", core=0)
        ok, errors = verify()
        self.assertFalse(ok)
        self.assertTrue(any("trajectory cell_8_M CPU affinity" in error for error in errors))
        trajectories[0]["payload"]["cpu_binding"] = _cpu_binding(0, node="node-a", core=9)
        ok, errors = verify()
        self.assertFalse(ok)
        self.assertTrue(any("trajectory cell_8_M physical package/core" in error for error in errors))
        trajectories[0]["payload"].pop("cpu_binding")
        ok, errors = verify()
        self.assertFalse(ok)
        self.assertTrue(any("trajectory cell_8_M is missing CPU binding" in error for error in errors))
        trajectories[0]["payload"]["cpu_binding"] = _cpu_binding(0, node="node-a", core=0)
        attempts[0].pop("cpu_binding")
        ok, errors = verify()
        self.assertFalse(ok)
        self.assertTrue(any("attempt cell_8_M is missing CPU binding" in error for error in errors))

    def test_run_all_fails_before_preread_when_fewer_than_16_physical_cores(self) -> None:
        staging = self.root / "issue36" / ".staging_round3_scaling"
        output = self.root / "issue36" / "round3_scaling"
        staging.parent.mkdir(parents=True)
        launcher = mock.Mock(side_effect=AssertionError("must not launch ranks"))
        with (
            mock.patch.object(scaling, "build_node_topology", return_value=_fake_node_topology(30)),
            mock.patch.object(scaling, "_pre_read_checkpoints") as preread,
        ):
            code = scaling.run_all(
                staging_dir=staging,
                output_dir=output,
                contract_digest=scaling.CONTRACT_DIGEST,
                ledger_round=3,
                results_dir=self.root / "missing-results",
                phase_launcher=launcher,
            )
        self.assertEqual(code, 1)
        launcher.assert_not_called()
        preread.assert_not_called()
        summary = json.loads((staging / "scaling_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "preliminary_failed")
        self.assertEqual(len(summary["selected_physical_core_cpus"]), 15)
        self.assertEqual(summary["node_cpu_topology"]["allocated_logical_cpu_count"], 30)
        self.assertTrue(any("fewer than 16 distinct physical cores" in item for item in summary["failures"]))
        self.assertTrue((staging / "scaling_report.md").is_file())

    def test_io_union_wait4_units_metrics_and_null_coverage(self) -> None:
        self.assertEqual(scaling.union_length([[0, 2], [1, 3], [2.5, 4], [6, 7]]), 5.0)
        self.assertEqual(scaling.linux_wait4_rss_mib(2048), 2.0)
        self.assertIsNone(scaling.linux_wait4_rss_mib(None))
        trajectories = [
            {"valid": True, "vmhwm_mib": float(index + 1)} for index in range(16)
        ]
        attempts = [
            {
                "attempt_wall_s": float(index + 1),
                "ru_maxrss_kib": 2048,
                "ckpt_read_interval": [0.0, 2.0],
                "trajectory_write_interval": [1.0, 3.0],
                "checkpoint_load_s": 2.0,
                "atomic_json_write_s": 2.0,
            }
            for index in range(16)
        ]
        metrics = scaling.phase_metrics(2, 8.0, trajectories, attempts, [2.0, 4.0])
        self.assertEqual(metrics["valid_trajectories_per_hour"], 7200.0)
        self.assertEqual(metrics["valid_trajectories_per_core_hour"], 3600.0)
        self.assertEqual(metrics["failure_rate"], 0.0)
        self.assertEqual(metrics["slowest_task_wall_s"], 16.0)
        self.assertAlmostEqual(metrics["straggler_ratio"], 16.0 / 8.5)
        self.assertEqual(metrics["child_vmhwm_median_mib"], 8.5)
        self.assertEqual(metrics["child_vmhwm_max_mib"], 16.0)
        self.assertEqual(metrics["wait4_ru_maxrss_max_mib"], 2.0)
        self.assertEqual(metrics["concurrent_worker_rss_upper_bound_mib"], 4.0)
        self.assertEqual(metrics["child_vmhwm_upper_bound_mib"], 31.0)
        self.assertAlmostEqual(metrics["phase_wall_clock_io_union_fraction"], 0.5)
        empty = scaling.phase_metrics(2, 8.0, [], [], [2.0, 2.0])
        self.assertIsNone(empty["slowest_task_wall_s"])
        self.assertIsNone(empty["straggler_ratio"])
        self.assertIsNone(empty["child_vmhwm_median_mib"])
        self.assertIsNone(empty["concurrent_worker_rss_upper_bound_mib"])
        self.assertIsNone(empty["wait4_ru_maxrss_median_mib"])
        self.assertIsNone(scaling._safe_ratio(3600.0, 0.0))

    def test_trajectory_gates_reject_missing_artifacts_nonfinite_and_audit_gaps(self) -> None:
        payload = _payload(8, "M")
        self.assertEqual(scaling.trajectory_gate_errors(payload), [])
        bad_finite = json.loads(json.dumps(payload))
        bad_finite["cycle_records"][0]["net_discharge_capacity_ah"] = None
        self.assertTrue(any("finite net_discharge_capacity" in item for item in scaling.trajectory_gate_errors(bad_finite)))
        bad_audit = json.loads(json.dumps(payload))
        bad_audit["cycle_records"][0]["tolerance_audit"].pop()
        self.assertTrue(any("tolerance audit" in item for item in scaling.trajectory_gate_errors(bad_audit)))
        missing_dir = self.root / "phase"
        (missing_dir / "trajectories").mkdir(parents=True)
        found = scaling._trajectory_records(missing_dir)
        self.assertEqual(len(found), 16)
        self.assertTrue(all(not item["valid"] for item in found))
        self.assertIn("missing trajectory artifact", found[0]["failure_reasons"])

    def test_schedule_gate_rejects_missing_duplicate_or_retry_attempts(self) -> None:
        good = [
            {"trajectory_id": item["trajectory_id"], "attempt_number": 1}
            for item in scaling.canonical_trajectories()
        ]
        self.assertEqual(scaling._attempt_schedule_gate(good), (True, []))
        ok, errors = scaling._attempt_schedule_gate(good[:-1])
        self.assertFalse(ok)
        self.assertTrue(errors)
        retried = [*good[:-1], dict(good[0]), {"trajectory_id": "duplicate", "attempt_number": 2}]
        ok, errors = scaling._attempt_schedule_gate(retried)
        self.assertFalse(ok)
        self.assertTrue(any("one-attempt" in error for error in errors))
        for concurrency in scaling.CONCURRENCY_LEVELS:
            scheduled = []
            for rank in range(concurrency):
                for index in scaling.static_round_robin_indices(rank, concurrency):
                    scheduled.append({
                        "trajectory_id": scaling.canonical_trajectories()[index]["trajectory_id"],
                        "attempt_number": 1,
                        "rank": rank,
                    })
            self.assertEqual(scaling._attempt_schedule_gate(scheduled, concurrency), (True, []))
            scheduled[0]["rank"] = concurrency
            ok, errors = scaling._attempt_schedule_gate(scheduled, concurrency)
            self.assertFalse(ok)
            self.assertTrue(any("round-robin" in error for error in errors))

    def test_bit_exact_comparison_detects_signed_zero_and_native_layout(self) -> None:
        left = _payload(8, "M")
        right = json.loads(json.dumps(left))
        left["native_state"]["values"][2] = 0.0
        left["native_state"]["bits"][2] = scaling._bits_for_float(0.0)
        right["native_state"]["values"][2] = -0.0
        right["native_state"]["bits"][2] = scaling._bits_for_float(-0.0)
        report = scaling.compare_optimized_trajectories(left, right)
        self.assertFalse(report["passed"])
        self.assertEqual(report["max_abs_diff"], 0.0)
        self.assertEqual(report["first_mismatch"]["path"], "native_state.bits")

        right = json.loads(json.dumps(left))
        right["native_state"]["layout"]["variable_names"] = ["other", "b"]
        report = scaling.compare_optimized_trajectories(left, right)
        self.assertFalse(report["passed"])
        self.assertTrue(any("layout" in error for error in report["errors"]))
        self.assertEqual(report["first_mismatch"]["path"], "native_state.layout")

    def test_baseline_round2_tolerances_and_final_native_diagnostic(self) -> None:
        left = _payload(8, "M")
        right = json.loads(json.dumps(left))
        for cycle in right["cycle_records"]:
            cycle["net_discharge_capacity_ah"] += 0.5e-6
            cycle["cumulative_model_time_s"] += 0.0005
            cycle["steps"][0]["start_time_s"] += 0.0005
        right["native_state"]["values"][0] += 0.01
        report = scaling.compare_baseline_optimized(left, right)
        self.assertTrue(report["passed"])
        self.assertAlmostEqual(report["final_native_state_max_abs_diff"], 0.01)
        right["cycle_records"][0]["net_discharge_capacity_ah"] += 1e-5
        report = scaling.compare_baseline_optimized(left, right)
        self.assertFalse(report["passed"])
        self.assertTrue(any("capacity" in error for error in report["errors"]))

    def _fake_launcher(
        self,
        *,
        fail_baseline_one: bool = False,
        fail_rank_process: tuple[str, int, int] | None = None,
    ):
        self.launched_phases = []

        def launch(commands, env, phase_dir):
            self.assertTrue(commands)
            phase_name = commands[0][commands[0].index("--phase-name") + 1]
            concurrency = int(commands[0][commands[0].index("--concurrency") + 1])
            self.assertEqual(len(commands), concurrency)
            self.assertTrue(all(command[0] == scaling.sys.executable for command in commands))
            self.assertTrue(all(env.get(key) == "1" for key in scaling.THREAD_ENV_VARS))
            self.launched_phases.append(phase_name)
            all_trajectories = scaling.canonical_trajectories()
            process_results = []
            for rank in range(concurrency):
                command = commands[rank]
                self.assertEqual(int(command[command.index("--rank") + 1]), rank)
                pin_cpu = int(command[command.index("--pin-cpu") + 1])
                binding = _cpu_binding(pin_cpu, core=pin_cpu // 2)
                attempts = []
                for index in scaling.static_round_robin_indices(rank, concurrency):
                    item = all_trajectories[index]
                    payload = _payload(item["cell_id"], item["action_id"])
                    payload["cpu_binding"] = binding
                    failed = fail_baseline_one and phase_name == "baseline_p1" and index == 0
                    if failed:
                        payload["valid"] = False
                        payload["failure_traceback"] = "RuntimeError: fake worker failure\ntraceback line"
                        payload["cycle_records"] = []
                    trajectory_path = phase_dir / "trajectories" / f"{item['trajectory_id']}.json"
                    scaling.atomic_json_write(trajectory_path, payload)
                    attempt = {
                        "rank": rank,
                        "trajectory_index": index,
                        "trajectory_id": item["trajectory_id"],
                        "attempt_number": 1,
                        "attempt_start_mono": 1.0,
                        "attempt_end_mono": 2.0,
                        "attempt_wall_s": 1.0,
                        "exit_code": 1 if failed else 0,
                        "ru_maxrss_kib": 4096,
                        "ckpt_read_interval": [1.0, 1.5],
                        "trajectory_write_interval": [1.6, 1.8],
                        "checkpoint_load_s": 0.5,
                        "atomic_json_write_s": 0.2,
                        "vmhwm_mib": payload.get("vmhwm_mib"),
                        "cpu_binding": binding,
                    }
                    attempts.append(attempt)
                    scaling.atomic_json_write(
                        phase_dir / "telemetry" / f"{item['trajectory_id']}.attempt.json", attempt
                    )
                    if failed:
                        (phase_dir / "logs" / f"{item['trajectory_id']}.log").write_text(
                            payload["failure_traceback"], encoding="utf-8"
                        )
                rank_exit_code = 1 if any(item["exit_code"] for item in attempts) else 0
                rank_record = {
                    "rank": rank,
                    "concurrency": concurrency,
                    "phase_name": phase_name,
                    **binding,
                    "attempt_count": len(attempts),
                    "attempts": attempts,
                    "rank_exit_code": rank_exit_code,
                }
                scaling.atomic_json_write(phase_dir / "telemetry" / f"rank_{rank}.json", rank_record)
                process_exit_code = rank_exit_code
                if fail_rank_process and fail_rank_process[:2] == (phase_name, rank):
                    process_exit_code = fail_rank_process[2]
                    (phase_dir / "logs" / f"rank_{rank}.log").write_text(
                        f"simulated rank exit {process_exit_code}\n", encoding="utf-8"
                    )
                else:
                    (phase_dir / "logs" / f"rank_{rank}.log").write_text("", encoding="utf-8")
                process_results.append(
                    {
                        "rank": rank,
                        "exit_code": process_exit_code,
                        "log_path": str(phase_dir / "logs" / f"rank_{rank}.log"),
                    }
                )
            return process_results

        return launch

    def _run_fake_batch(
        self,
        *,
        fail_baseline_one: bool = False,
        fail_rank_process: tuple[str, int, int] | None = None,
    ):
        results = self._fake_results_root()
        staging = self.root / "issue36" / ".staging_round3_scaling"
        output = self.root / "issue36" / "round3_scaling"
        staging.parent.mkdir(parents=True)
        launcher = self._fake_launcher(
            fail_baseline_one=fail_baseline_one,
            fail_rank_process=fail_rank_process,
        )
        with mock.patch.object(scaling, "build_node_topology", return_value=_fake_node_topology()):
            exit_code = scaling.run_all(
                staging_dir=staging,
                output_dir=output,
                contract_digest=scaling.CONTRACT_DIGEST,
                ledger_round=3,
                results_dir=results,
                phase_launcher=launcher,
            )
        return exit_code, staging, output

    def test_run_all_is_staging_only_then_finalize_atomically_publishes(self) -> None:
        code, staging, output = self._run_fake_batch()
        self.assertEqual(code, 0)
        self.assertEqual(self.launched_phases, [phase[0] for phase in scaling.PHASES])
        self.assertTrue(staging.is_dir())
        self.assertFalse(output.exists())
        summary = json.loads((staging / "scaling_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "preliminary_passed")
        self.assertEqual(len(summary["phases"]), 6)
        self.assertEqual(summary["selected_physical_core_cpus"], list(range(0, 32, 2)))
        self.assertTrue(summary["gates"]["optimized_cross_concurrency_bit_exact"])
        self.assertTrue(summary["gates"]["baseline_vs_optimized_p1_round2_tolerances"])
        self.assertTrue(summary["gates"]["all_phase_launchers_exit_zero"])
        finalized = scaling.finalize(
            staging_dir=staging,
            output_dir=output,
            slurm_job_id="12345",
            sacct_state="COMPLETED",
            sacct_exit_code="0:0",
            sacct_elapsed_s=1800,
            sacct_nodelist="c4",
            sacct_alloc_cpus=32,
            sacct_alloc_tres="cpu=32,mem=120G,billing=32",
        )
        self.assertFalse(staging.exists())
        self.assertTrue(output.is_dir())
        self.assertEqual(finalized["status"], "finalized")
        self.assertEqual(finalized["slurm_allocated_cpu_hours"], 16.0)
        self.assertEqual(finalized["slurm_billed_cpu_hours"], 16.0)
        self.assertEqual(finalized["selected_physical_core_capacity_hours"], 8.0)
        self.assertEqual(
            finalized["slurm_accounting"]["alloc_cpus"], 32
        )
        self.assertEqual(
            finalized["slurm_accounting"]["alloc_tres"],
            "cpu=32,mem=120G,billing=32",
        )
        expected_active_core_hours = sum(
            phase["concurrency"] * phase["wall_s"]
            for phase in finalized["phases"].values()
        ) / 3600.0
        self.assertEqual(finalized["active_phase_physical_core_hours"], expected_active_core_hours)
        self.assertEqual(
            finalized["slurm_accounting"]["active_phase_physical_core_hours"],
            expected_active_core_hours,
        )
        self.assertGreaterEqual(finalized["report_publish_time_s"], 0.0)
        report_text = (output / "scaling_report.md").read_text(encoding="utf-8")
        self.assertIn("Slurm accounting", report_text)
        self.assertIn("12345", report_text)
        self.assertIn("8.0", report_text)
        self.assertIn("Slurm allocated CPU-hours: `16.0`", report_text)
        self.assertIn("Slurm billed CPU-hours: `16.0`", report_text)

    def test_finalize_without_alloc_tres_billing_keeps_billed_cpu_hours_null(self) -> None:
        _, staging, output = self._run_fake_batch()
        finalized = scaling.finalize(
            staging_dir=staging,
            output_dir=output,
            slurm_job_id="12346",
            sacct_state="COMPLETED",
            sacct_exit_code="0:0",
            sacct_elapsed_s=900,
            sacct_nodelist="c4",
            sacct_alloc_cpus=32,
            sacct_alloc_tres="cpu=32,mem=120G",
        )
        self.assertEqual(finalized["slurm_allocated_cpu_hours"], 8.0)
        self.assertIsNone(finalized["slurm_billed_cpu_hours"])
        self.assertIsNone(finalized["slurm_accounting"]["billing_cpus"])
        self.assertEqual(finalized["slurm_accounting"]["alloc_tres"], "cpu=32,mem=120G")
        report_text = (output / "scaling_report.md").read_text(encoding="utf-8")
        self.assertIn("Slurm billed CPU-hours: `None`", report_text)

    def test_default_popen_launcher_preserves_each_rank_exit_code_and_log(self) -> None:
        phase_dir = self.root / "phase"
        commands = [
            ["python", "scaling.py", "--rank", "0"],
            ["python", "scaling.py", "--rank", "1"],
        ]
        processes = [mock.Mock(), mock.Mock()]
        processes[0].wait.return_value = 0
        processes[1].wait.return_value = 23
        with mock.patch.object(scaling.subprocess, "Popen", side_effect=processes) as popen:
            result = scaling._default_phase_launcher(commands, {"OMP_NUM_THREADS": "1"}, phase_dir)
        self.assertEqual([item["exit_code"] for item in result], [0, 23])
        self.assertEqual([item["rank"] for item in result], [0, 1])
        self.assertEqual(
            [Path(item["log_path"]).name for item in result],
            ["rank_0.log", "rank_1.log"],
        )
        self.assertTrue(all(Path(item["log_path"]).is_file() for item in result))
        self.assertEqual(popen.call_count, 2)
        self.assertTrue(all(call.kwargs["stderr"] == scaling.subprocess.STDOUT for call in popen.call_args_list))

    def test_nonzero_rank_process_fails_phase_launcher_gate_and_preserves_details(self) -> None:
        code, staging, output = self._run_fake_batch(
            fail_rank_process=("baseline_p1", 0, 23)
        )
        self.assertEqual(code, 1)
        self.assertFalse(output.exists())
        summary = json.loads((staging / "scaling_summary.json").read_text(encoding="utf-8"))
        baseline = summary["phases"]["baseline_p1"]
        self.assertEqual(baseline["rank_exit_codes"]["0"], 23)
        self.assertEqual(baseline["rank_processes"][0]["exit_code"], 23)
        self.assertEqual(
            baseline["rank_processes"][0]["log_path"],
            str(staging / "baseline_p1" / "logs" / "rank_0.log"),
        )
        self.assertIn(
            "simulated rank exit 23",
            Path(baseline["rank_processes"][0]["log_path"]).read_text(encoding="utf-8"),
        )
        self.assertFalse(summary["gates"]["all_phase_launchers_exit_zero"])
        self.assertTrue(any("rank 0 process exit code was 23" in item for item in summary["failures"]))

    def test_failed_fake_child_preserves_staging_traceback_and_fixed_denominator(self) -> None:
        code, staging, output = self._run_fake_batch(fail_baseline_one=True)
        self.assertEqual(code, 1)
        self.assertTrue(staging.is_dir())
        self.assertFalse(output.exists())
        summary = json.loads((staging / "scaling_summary.json").read_text(encoding="utf-8"))
        baseline = summary["phases"]["baseline_p1"]
        self.assertEqual(baseline["metrics"]["fixed_denominator"], 16)
        self.assertEqual(baseline["metrics"]["failure_rate"], 1 / 16)
        self.assertEqual(baseline["valid_trajectories"], 15)
        self.assertEqual(baseline["rank_exit_codes"]["0"], 1)
        log = staging / "baseline_p1/logs/cell_8_M.log"
        self.assertIn("traceback line", log.read_text(encoding="utf-8"))
        self.assertTrue((staging / "baseline_p1/phase_summary.json").is_file())

    def test_finalize_refuses_failed_sacct_elapsed_and_existing_target(self) -> None:
        _, staging, output = self._run_fake_batch()
        with self.assertRaisesRegex(ValueError, "sacct"):
            scaling.finalize(
                staging_dir=staging,
                output_dir=output,
                slurm_job_id="12345",
                sacct_state="FAILED",
                sacct_exit_code="1:0",
                sacct_elapsed_s=10,
                sacct_nodelist="c4",
                sacct_alloc_cpus=32,
            )
        with self.assertRaisesRegex(ValueError, "sacct"):
            scaling.finalize(
                staging_dir=staging,
                output_dir=output,
                slurm_job_id="12345",
                sacct_state="COMPLETED",
                sacct_exit_code="0:0",
                sacct_elapsed_s=3601,
                sacct_nodelist="c4",
                sacct_alloc_cpus=32,
            )
        output.mkdir()
        with self.assertRaisesRegex(FileExistsError, "output-dir"):
            scaling.finalize(
                staging_dir=staging,
                output_dir=output,
                slurm_job_id="12345",
                sacct_state="COMPLETED",
                sacct_exit_code="0:0",
                sacct_elapsed_s=10,
                sacct_nodelist="c4",
                sacct_alloc_cpus=32,
            )
        self.assertTrue(staging.is_dir())


if __name__ == "__main__":
    unittest.main()
