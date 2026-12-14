"""Runtime-only timing hooks for the MJ1 native CCCV/RPT benchmark.

The profiler patches Python callables only while its context manager is active.
It does not change model construction or solver inputs apart from enabling the
requested IDAKLU ``print_stats`` option on solver instances returned by the
registered factory.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager, redirect_stdout
from dataclasses import dataclass, field
import functools
import io
import math
import re
import time
from typing import Any, Callable, Iterator, Mapping


PHASE_NAMES = (
    "forward_and_model_init_s",
    "wetted_domain_mapping_s",
    "initial_state_audit_s",
    "experiment_simulation_init_s",
    "solve_build_for_experiment_s",
    "solve_step_setup_s",
    "solve_step_consistent_ic_s",
    "solve_step_integration_s",
    "solve_step_other_s",
    "post_solve_extraction_and_boundary_s",
)

COUNT_NAMES = (
    "forward_init_count",
    "dfn_model_build_count",
    "wetted_domain_mapping_count",
    "initial_state_audit_count",
    "conservation_gate_count",
    "solver_factory_count",
    "audit_sim_build_count",
    "experiment_sim_init_count",
    "simulations_clear_count",
    "build_for_experiment_count",
    "param_process_model_count",
    "discretise_model_count",
    "solver_copy_count",
    "solver_setup_count",
    "solver_full_setup_count",
    "solver_ic_only_setup_count",
    "step_cache_hit_count",
    "step_cache_miss_count",
    "audit_cache_hit_count",
    "audit_cache_miss_count",
    "consistent_ic_count",
    "step_solve_count",
)

_ACTIVE_PROFILER: "RuntimeProfiler | None" = None


def _stat_pattern(label: str) -> re.Pattern[str]:
    return re.compile(rf"(?:{label})\s*[:=]\s*(-?\d+)", re.IGNORECASE)


_IDAKLU_STAT_PATTERNS = {
    "nsteps": _stat_pattern(r"(?:number of steps|nsteps)"),
    "nfevals": _stat_pattern(
        r"(?:number of calls to residual function|number of residual evaluations|"
        r"number of rhs evaluations|nfevals)"
    ),
    "njevals": _stat_pattern(r"(?:number of jacobian evaluations|njevals)"),
    "netfails": _stat_pattern(r"(?:number of error test failures|netfails)"),
    "ncfn": _stat_pattern(
        r"(?:number of nonlinear convergence failures|ncfn)"
    ),
}


def parse_idaklu_print_stats(output: str) -> dict[str, int] | None:
    """Parse one complete ``pybammsolvers 0.6.0`` solver-statistics block.

    ``None`` means the captured text did not contain all five requested SUNDIALS
    counters. When a call prints more than one complete block, the last block
    is the solve result for that step.
    """
    if not isinstance(output, str) or not output.strip():
        return None
    matches: dict[str, list[int]] = {
        name: [int(value) for value in pattern.findall(output)]
        for name, pattern in _IDAKLU_STAT_PATTERNS.items()
    }
    if any(not values for values in matches.values()):
        return None
    return {name: values[-1] for name, values in matches.items()}


def reconcile_exclusive_phases(
    outer_wall_s: float, phase_seconds: Mapping[str, float]
) -> dict[str, float]:
    """Return the measured phase sum and the unassigned outer wall residual."""
    outer = float(outer_wall_s)
    if not math.isfinite(outer) or outer < 0:
        raise ValueError("outer_wall_s must be finite and nonnegative")
    total = math.fsum(float(phase_seconds.get(name, 0.0)) for name in PHASE_NAMES)
    residual = outer - total
    return {
        "phase_sum_s": total,
        "unaccounted_overhead_s": residual,
        "unaccounted_overhead_fraction": residual / outer if outer else 0.0,
    }


def solve_exclusive_breakdown(
    solve_wall_s: float,
    *,
    build_for_experiment_s: float,
    solver_setup_s: float,
    consistent_ic_s: float,
    integration_s: float,
) -> dict[str, float]:
    """Partition Simulation.solve wall time without counting integration twice."""
    wall = float(solve_wall_s)
    build = float(build_for_experiment_s)
    setup = float(solver_setup_s)
    consistent = float(consistent_ic_s)
    integration = float(integration_s)
    other = wall - math.fsum((build, setup, consistent, integration))
    return {
        "solve_wall_s": wall,
        "solve_build_for_experiment_s": build,
        "solve_step_setup_s": setup,
        "solve_step_consistent_ic_s": consistent,
        "solve_step_integration_s": integration,
        "solve_step_other_s": other,
    }


@dataclass
class _SolveFrame:
    started: float
    build_s: float = 0.0
    setup_s: float = 0.0
    full_setup_s: float = 0.0
    ic_only_setup_s: float = 0.0
    consistent_s: float = 0.0
    integration_s: float = 0.0
    integration_timer_missing: int = 0


@dataclass
class _Item:
    item_id: str
    kind: str
    metadata: dict[str, Any]
    started: float
    outer_wall_s: float | None = None
    phases: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    counts: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    details: dict[str, float] = field(default_factory=lambda: defaultdict(float))
    step_attempts: list[dict[str, Any]] = field(default_factory=list)
    step_phase: str | None = None
    parsed_stats: dict[str, Any] | None = None


class RuntimeProfiler:
    """Collect non-overlapping timings while Python-level CCCV/RPT code runs."""

    def __init__(self) -> None:
        self.items: dict[str, _Item] = {}
        self.current_item_id: str | None = None
        self._rpt_open_item_id: str | None = None
        self._audit_active = 0
        self._post_solve_active = 0
        self._pending_audit: dict[str, Any] | None = None
        self._solve_stack: list[_SolveFrame] = []
        self._restore: list[tuple[Any, str, Any]] = []
        self._factory_globals_restore: list[tuple[dict[str, Any], str, Any]] = []
        self._stdout_capture_overhead_s = 0.0
        self._captured_stdout_characters = 0
        self._solver_options: dict[str, Any] | None = None
        self._installed = False

    @property
    def current(self) -> _Item | None:
        if self.current_item_id is None:
            return None
        return self.items.get(self.current_item_id)

    def _new_item(self, item_id: str, kind: str, metadata: Mapping[str, Any] | None = None) -> _Item:
        if item_id in self.items:
            raise ValueError(f"duplicate profiler item {item_id!r}")
        item = _Item(
            item_id=item_id,
            kind=kind,
            metadata=dict(metadata or {}),
            started=time.perf_counter(),
        )
        self.items[item_id] = item
        return item

    @contextmanager
    def item(self, item_id: str, kind: str, metadata: Mapping[str, Any] | None = None):
        """Measure one cycle or batch, including all nested phase hooks."""
        old_id = self.current_item_id
        self._new_item(item_id, kind, metadata)
        self.current_item_id = item_id
        try:
            yield self.items[item_id]
        finally:
            self.finish_item(item_id)
            self.current_item_id = old_id

    def _open_rpt_item(self, batch: Mapping[str, Any]) -> None:
        batch_index = int(batch["batch_index"])
        item_id = f"rpt_batch_{batch_index:02d}"
        if self._rpt_open_item_id == item_id:
            return
        if self._rpt_open_item_id is not None:
            self.finish_item(self._rpt_open_item_id)
        metadata = {
            key: batch.get(key)
            for key in (
                "batch_index", "mode_c_rate", "kind", "soc_index",
                "nominal_soc_target_pct", "reference_id",
            )
        }
        self._new_item(item_id, "rpt_batch", metadata)
        self.current_item_id = item_id
        self._rpt_open_item_id = item_id

    def observe_rpt_progress(self, progress: Mapping[str, Any]) -> None:
        """Open before a batch's solver factory and close after acceptance bookkeeping."""
        batch = progress.get("current_batch")
        if isinstance(batch, Mapping) and batch.get("batch_index") is not None:
            batch_index = int(batch["batch_index"])
            item_id = f"rpt_batch_{batch_index:02d}"
            existing = self.items.get(item_id)
            if existing is not None and existing.outer_wall_s is not None:
                return
            accepted = batch.get("accepted_for_continuation") is True
            failed = progress.get("status") not in (None, "running", "completed")
            if existing is None and (accepted or failed):
                return
            self._open_rpt_item(batch)
            if self._rpt_open_item_id == item_id and (accepted or failed):
                self.finish_item(item_id)
                self.current_item_id = None
                self._rpt_open_item_id = None

    def finish_item(self, item_id: str) -> None:
        item = self.items[item_id]
        if item.outer_wall_s is not None:
            return
        self._flush_pending_audit(item_id)
        item.outer_wall_s = max(0.0, time.perf_counter() - item.started)
        self._parse_item_stats(item)

    def _flush_pending_audit(self, item_id: str) -> None:
        pending = self._pending_audit
        if pending is None or pending.get("item_id") != item_id:
            return
        self.record_phase("initial_state_audit_s", pending["evaluation_s"])
        item = self.items[item_id]
        item.details["audit_expression_evaluation_s"] += pending["evaluation_s"]
        self._pending_audit = None

    def record_phase(self, name: str, seconds: float) -> None:
        if name not in PHASE_NAMES:
            raise KeyError(f"unknown profiler phase {name!r}")
        item = self.current
        if item is not None:
            item.phases[name] += float(seconds)

    def record_detail(self, name: str, seconds: float) -> None:
        item = self.current
        if item is not None:
            item.details[name] += float(seconds)

    def increment(self, name: str, amount: int = 1) -> None:
        if name not in COUNT_NAMES:
            raise KeyError(f"unknown profiler count {name!r}")
        item = self.current
        if item is not None:
            item.counts[name] += int(amount)

    def _top_phase_sum(self, item: _Item) -> float:
        return math.fsum(item.phases.get(name, 0.0) for name in PHASE_NAMES)

    def _parse_item_stats(self, item: _Item) -> None:
        rows = []
        parsed = []
        for attempt_index, attempt in enumerate(item.step_attempts):
            stats = parse_idaklu_print_stats(attempt.get("stdout", ""))
            row = {
                "step_index": attempt_index,
                "phase": attempt.get("phase"),
                "step_solve_wall_s": attempt.get("step_solve_wall_s"),
                "integration_time_s": attempt.get("integration_time_s"),
                "solver_setup_s": attempt.get("solver_setup_s"),
                "consistent_ic_s": attempt.get("consistent_ic_s"),
                "failed": bool(attempt.get("failed")),
                "failure": attempt.get("failure"),
                "stats": stats,
                "stats_reason": None if stats is not None else "missing_or_incomplete_print_stats_block",
            }
            rows.append(row)
            if stats is not None:
                parsed.append(stats)
        coverage = len(parsed) / len(rows) if rows else 0.0
        complete = bool(rows) and len(parsed) == len(rows)
        totals = None
        reason = None
        if complete:
            totals = {
                name: sum(int(stats[name]) for stats in parsed)
                for name in ("nsteps", "nfevals", "njevals", "netfails", "ncfn")
            }
        elif rows:
            reason = "one_or_more_steps_did_not_emit_a_complete_parseable_stats_block"
        else:
            reason = "no_solver_step_attempts_were_captured"
        item.parsed_stats = {
            "per_step": rows,
            "totals": totals,
            "reason": reason,
            "parsed_step_coverage_ratio": coverage,
            "parsed_step_count": len(parsed),
            "step_attempt_count": len(rows),
            "experiment_step_failures": sum(bool(row["failed"]) for row in rows),
        }

    def totals(self) -> dict[str, Any]:
        phases = {
            phase: math.fsum(item.phases.get(phase, 0.0) for item in self.items.values())
            for phase in PHASE_NAMES
        }
        phases["solve_step_setup_s"] = math.fsum((
            math.fsum(item.details.get("solve_step_full_setup_s", 0.0) for item in self.items.values()),
            math.fsum(item.details.get("solve_step_ic_only_setup_s", 0.0) for item in self.items.values()),
        ))
        counts = {
            name: sum(item.counts.get(name, 0) for item in self.items.values())
            for name in COUNT_NAMES
        }
        outer = math.fsum(
            float(item.outer_wall_s or 0.0)
            for item in self.items.values()
        )
        return {
            "outer_wall_s": outer,
            "phase_seconds": phases,
            "phase_reconciliation": reconcile_exclusive_phases(outer, phases),
            "counts": counts,
            "items": [self.item_to_dict(item) for item in self.items.values()],
            "stdout_capture": {
                "enabled": True,
                "capture_overhead_included_in_solve_wall": True,
                "wrapper_bookkeeping_wall_s": self._stdout_capture_overhead_s,
                "captured_characters": self._captured_stdout_characters,
                "note": (
                    "Stats output redirection and py::print formatting are included in solve wall time; "
                    "the profiler reports redirection bookkeeping separately, but cannot isolate native print cost."
                ),
            },
            "idaklu_options": self._solver_options,
        }

    @staticmethod
    def item_to_dict(item: _Item) -> dict[str, Any]:
        outer = float(item.outer_wall_s or 0.0)
        phases = dict(item.phases)
        phases["solve_step_setup_s"] = math.fsum((
            item.details.get("solve_step_full_setup_s", 0.0),
            item.details.get("solve_step_ic_only_setup_s", 0.0),
        ))
        reconciliation = reconcile_exclusive_phases(outer, phases)
        return {
            "item_id": item.item_id,
            "kind": item.kind,
            **item.metadata,
            "outer_wall_s": item.outer_wall_s,
            "phase_seconds": phases,
            "counts": {name: int(item.counts.get(name, 0)) for name in COUNT_NAMES},
            "detail_seconds": dict(item.details),
            "phase_reconciliation": reconciliation,
            "idaklu_stats": item.parsed_stats,
        }

    def _patch(self, owner: Any, name: str, replacement: Any) -> None:
        had_own = hasattr(owner, "__dict__") and name in owner.__dict__
        original = owner.__dict__[name] if had_own else getattr(owner, name)
        self._restore.append((owner, name, had_own, original))
        setattr(owner, name, replacement)

    def _wrap(self, owner: Any, name: str, factory: Callable[[Any], Any]) -> None:
        original = getattr(owner, name)
        self._patch(owner, name, factory(original))

    def instrument_solver_factory(self, factory: Callable[[], Any]) -> Callable[[], Any]:
        """Enable print_stats on returned solvers while retaining every other option."""
        namespace = getattr(factory, "__globals__", None)
        if isinstance(namespace, dict):
            builder = namespace.get("build_registered_idaklu_solver")
            if (
                callable(builder)
                and not getattr(builder, "_perf_profiled", False)
                and getattr(builder, "__wrapped__", None) is None
            ):
                @functools.wraps(builder)
                def timed_builder(*args, **kwargs):
                    started = time.perf_counter()
                    try:
                        return builder(*args, **kwargs)
                    finally:
                        self.record_detail(
                            "build_registered_idaklu_solver_s",
                            time.perf_counter() - started,
                        )

                timed_builder._perf_profiled = True
                self._factory_globals_restore.append(
                    (namespace, "build_registered_idaklu_solver", builder)
                )
                namespace["build_registered_idaklu_solver"] = timed_builder

        @functools.wraps(factory)
        def wrapped_factory(*args, **kwargs):
            started = time.perf_counter()
            self.increment("solver_factory_count")
            try:
                solver = factory(*args, **kwargs)
                options = getattr(solver, "options", None)
                if not isinstance(options, dict):
                    options = getattr(solver, "_options", None)
                if not isinstance(options, dict):
                    raise TypeError("registered IDAKLU solver does not expose mutable options")
                options["print_stats"] = True
                self._solver_options = {
                    "options": dict(options),
                    "rtol": getattr(solver, "rtol", None),
                    "atol": getattr(solver, "atol", None),
                    "root_method": type(getattr(solver, "root_method", None)).__name__,
                    "root_tol": getattr(getattr(solver, "root_method", None), "tol", None),
                    "root_step_tol": getattr(getattr(solver, "root_method", None), "step_tol", None),
                }
                return solver
            finally:
                elapsed = time.perf_counter() - started
                self.record_phase("forward_and_model_init_s", elapsed)
                self.record_detail("solver_factory_s", elapsed)

        return wrapped_factory

    def _wrap_call(self, name: str, count: str | None = None, detail: str | None = None):
        def factory(original):
            @functools.wraps(original)
            def wrapped(*args, **kwargs):
                item = self.current
                if item is None:
                    return original(*args, **kwargs)
                if count:
                    self.increment(count)
                started = time.perf_counter()
                try:
                    return original(*args, **kwargs)
                finally:
                    elapsed = time.perf_counter() - started
                    if name in PHASE_NAMES:
                        self.record_phase(name, elapsed)
                    if detail:
                        self.record_detail(detail, elapsed)
            return wrapped
        return factory

    def _install_hooks(self) -> None:
        import pybamm
        from pybamm.solvers.base_solver import BaseSolver
        from pybamm.solvers.idaklu_solver import IDAKLUSolver

        import cccv_simulation.ageing_forward as ageing
        import cccv_simulation.endpoint_state as endpoint_state
        import cccv_simulation.rpt_protocol as rpt
        import cccv_simulation.state_transfer as state_transfer
        import cccv_simulation.wetted_domain as wetted
        import cccv_simulation.wetted_domain_boundary as boundary
        import cccv_simulation.wetted_domain_forward as forward
        import cccv_simulation.step_runtime_cache as runtime_cache

        self._wrap(
            forward.JouleMj1WettedDomainForward,
            "__init__",
            lambda original: self._init_wrapper(original),
        )
        self._wrap(
            forward,
            "build_registered_idaklu_solver",
            self._wrap_call("", detail="build_registered_idaklu_solver_s"),
        )
        self._wrap(
            forward,
            "build_joule_mj1_wetted_domain_dfn",
            self._wrap_call("", count="dfn_model_build_count", detail="dfn_model_build_s"),
        )
        self._wrap(
            forward,
            "initialise_wetted_domain_from_state",
            self._wrap_call(
                "wetted_domain_mapping_s",
                count="wetted_domain_mapping_count",
                detail="wetted_domain_mapping_s",
            ),
        )
        self._wrap(forward, "evaluate_wetted_initial_state", lambda original: self._audit_wrapper(original))
        self._wrap(
            forward.JouleMj1WettedDomainForward,
            "_simulation",
            lambda original: self._experiment_simulation_wrapper(original),
        )
        self._wrap(
            forward.JouleMj1WettedDomainForward,
            "_run",
            lambda original: self._domain_run_wrapper(original),
        )
        self._wrap(
            ageing.JouleMj1SevenDForward,
            "_run",
            lambda original: self._base_run_wrapper(original),
        )
        self._wrap(
            ageing.JouleMj1SevenDForward,
            "_step_evidence",
            self._wrap_call("", detail="step_evidence_s"),
        )
        self._wrap(
            forward.JouleMj1WettedDomainForward,
            "run_coupled_m_cycle",
            lambda original: self._coupled_wrapper(original),
        )
        self._wrap(
            forward.JouleMj1WettedDomainForward,
            "run_coupled_rpt_batch",
            lambda original: self._coupled_wrapper(original),
        )

        def cache_lookup_wrapper(original, hit_name, miss_name):
            @functools.wraps(original)
            def wrapped(*args, **kwargs):
                result = original(*args, **kwargs)
                if self.current is not None:
                    self.increment(hit_name if result is not None else miss_name)
                return result
            return wrapped

        self._wrap(
            runtime_cache.StepRuntimeCache,
            "lookup_step",
            lambda original: cache_lookup_wrapper(
                original, "step_cache_hit_count", "step_cache_miss_count"
            ),
        )
        self._wrap(
            runtime_cache.StepRuntimeCache,
            "lookup_audit",
            lambda original: cache_lookup_wrapper(
                original, "audit_cache_hit_count", "audit_cache_miss_count"
            ),
        )
        self._wrap(
            runtime_cache,
            "remap_solution_to_discretised_y0",
            lambda original: self._runtime_y0_remap_wrapper(original),
        )

        self._wrap(pybamm.Simulation, "__init__", lambda original: self._audit_sim_init_wrapper(original))
        self._wrap(pybamm.Simulation, "build", lambda original: self._audit_sim_build_wrapper(original))
        self._wrap(pybamm.Simulation, "solve", lambda original: self._simulation_solve_wrapper(original))
        self._wrap(
            pybamm.Simulation,
            "build_for_experiment",
            lambda original: self._build_experiment_wrapper(original),
        )
        if hasattr(pybamm.Simulation, "_get_built_experiment_model"):
            self._wrap(
                pybamm.Simulation,
                "_get_built_experiment_model",
                lambda original: self._set_step_phase_wrapper(original),
            )

        self._wrap(
            pybamm.ParameterValues,
            "process_model",
            self._wrap_call("", count="param_process_model_count", detail="parameter_process_model_s"),
        )
        self._wrap(
            pybamm.Discretisation,
            "process_model",
            self._wrap_call("", count="discretise_model_count", detail="discretise_model_s"),
        )
        if hasattr(BaseSolver, "copy"):
            self._wrap(
                BaseSolver,
                "copy",
                self._wrap_call("", count="solver_copy_count", detail="solver_copy_s"),
            )
        setup_owner = IDAKLUSolver if "set_up" in IDAKLUSolver.__dict__ else BaseSolver
        self._wrap(
            setup_owner,
            "set_up",
            lambda original: self._solver_setup_wrapper(original),
        )
        self._wrap(
            IDAKLUSolver,
            "calculate_consistent_state",
            lambda original: self._consistent_ic_wrapper(original),
        )
        integration_owner = (
            IDAKLUSolver if "_integrate" in IDAKLUSolver.__dict__ else BaseSolver
        )
        self._wrap(integration_owner, "_integrate", lambda original: self._integrate_wrapper(original))
        self._wrap(BaseSolver, "step", lambda original: self._step_wrapper(original))

        self._wrap(forward, "extract_wetted_domain_observables", self._detail_wrapper("extract_wetted_domain_observables_s"))
        self._wrap(forward, "extract_wetted_solid_lithium", self._detail_wrapper("extract_wetted_solid_lithium_s"))
        self._wrap(forward, "advance_accessible_domain_boundary", self._detail_wrapper("advance_accessible_domain_boundary_s"))
        self._wrap(boundary, "advance_accessible_domain_boundary", self._detail_wrapper("advance_accessible_domain_boundary_s"))
        self._wrap(state_transfer, "cache_physical_state", self._phase_detail_wrapper("post_solve_extraction_and_boundary_s", "cache_physical_state_s"))
        self._wrap(rpt, "cache_physical_state", self._phase_detail_wrapper("post_solve_extraction_and_boundary_s", "cache_physical_state_s"))
        self._wrap(rpt, "rebuild_boundary_and_handoff", self._phase_detail_wrapper("post_solve_extraction_and_boundary_s", "rebuild_boundary_and_handoff_s"))
        self._wrap(rpt, "_validate_rpt_batch_record", self._outer_only_phase_detail_wrapper("post_solve_extraction_and_boundary_s", "rpt_validate_batch_record_s"))
        self._wrap(rpt, "_negative_jtot_atol_audit_matches_batch", self._outer_only_phase_detail_wrapper("post_solve_extraction_and_boundary_s", "rpt_jtot_audit_match_s"))
        self._wrap(rpt, "_progress_snapshot", self._outer_only_phase_detail_wrapper("post_solve_extraction_and_boundary_s", "rpt_progress_snapshot_s"))
        if hasattr(rpt, "asdict"):
            self._wrap(rpt, "asdict", self._outer_only_phase_detail_wrapper("post_solve_extraction_and_boundary_s", "rpt_record_asdict_s"))
        last_state_prop = getattr(pybamm.Solution, "last_state", None)
        if hasattr(last_state_prop, "func") and callable(last_state_prop.func):
            self._patch(
                last_state_prop,
                "func",
                self._outer_only_phase_detail_wrapper(
                    "post_solve_extraction_and_boundary_s", "solution_last_state_s"
                )(last_state_prop.func),
            )
        self._wrap(endpoint_state, "save_endpoint_checkpoint", self._detail_wrapper("checkpoint_save_hook_s"))

        # cccv_engine imported this function directly before the profiler starts.
        import cccv_simulation.cccv_engine as engine_module
        self._wrap(engine_module, "rebuild_boundary_and_handoff", self._phase_detail_wrapper(
            "post_solve_extraction_and_boundary_s", "rebuild_boundary_and_handoff_s"
        ))
        for fn_name, detail_name in (
            ("_jsonable", "cycle_jsonable_s"),
            ("_compact_forward", "cycle_compact_forward_s"),
        ):
            if hasattr(engine_module, fn_name):
                self._wrap(
                    engine_module,
                    fn_name,
                    self._outer_only_phase_detail_wrapper(
                        "post_solve_extraction_and_boundary_s", detail_name
                    ),
                )

    def _init_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            started = time.perf_counter()
            self.increment("forward_init_count")
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                self.record_phase("forward_and_model_init_s", elapsed)
                self.record_detail("wetted_forward_init_s", elapsed)
        return wrapped

    def _audit_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            if self.current is not None:
                self.increment("initial_state_audit_count")
            self._audit_active += 1
            started = time.perf_counter()
            try:
                result = original(*args, **kwargs)
            except Exception:
                now = time.perf_counter()
                self._pending_audit = {
                    "item_id": self.current_item_id,
                    "evaluation_s": now - started,
                    "returned_at": now,
                }
                raise
            else:
                now = time.perf_counter()
                self._pending_audit = {
                    "item_id": self.current_item_id,
                    "evaluation_s": now - started,
                    "returned_at": now,
                }
                return result
            finally:
                self._audit_active = max(0, self._audit_active - 1)
        return wrapped

    def _audit_sim_init_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            if not self._audit_active or self.current is None:
                return original(*args, **kwargs)
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                self.current.details["audit_simulation_init_s"] += time.perf_counter() - started
        return wrapped

    def _audit_sim_build_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            if not self._audit_active or self.current is None:
                return original(*args, **kwargs)
            started = time.perf_counter()
            self.increment("audit_sim_build_count")
            try:
                return original(*args, **kwargs)
            finally:
                self.current.details["audit_simulation_build_s"] += time.perf_counter() - started
        return wrapped

    def _base_run_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            pending = self._pending_audit
            if pending and pending.get("item_id") == self.current_item_id and self.current is not None:
                comparison_s = max(0.0, time.perf_counter() - (pending.get("returned_at") or time.perf_counter()))
                audit_sim = self.current.details.get("audit_simulation_init_s", 0.0)
                audit_build = self.current.details.get("audit_simulation_build_s", 0.0)
                audit_expr = max(0.0, pending["evaluation_s"] - audit_sim - audit_build)
                self.record_phase("initial_state_audit_s", pending["evaluation_s"] + comparison_s)
                self.record_detail("audit_expression_evaluation_s", audit_expr)
                self.record_detail("audit_conservation_comparison_s", comparison_s)
                self._pending_audit = None
            return original(*args, **kwargs)
        return wrapped

    def _domain_run_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            self.increment("simulations_clear_count")
            return original(*args, **kwargs)
        return wrapped

    def _experiment_simulation_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(instance, key, specs, *args, **kwargs):
            is_new = key not in getattr(instance, "_simulations", {})
            if self.current is not None and is_new:
                self.increment("experiment_sim_init_count")
            started = time.perf_counter()
            try:
                return original(instance, key, specs, *args, **kwargs)
            finally:
                if self.current is not None:
                    self.record_phase(
                        "experiment_simulation_init_s", time.perf_counter() - started
                    )
        return wrapped

    def _coupled_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            item = self.current
            if item is None:
                return original(*args, **kwargs)
            self.increment("conservation_gate_count")
            before = self._top_phase_sum(item)
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                nested = self._top_phase_sum(item) - before
                exclusive = elapsed - nested
                self.record_phase("post_solve_extraction_and_boundary_s", exclusive)
                self.record_detail("coupled_boundary_exclusive_s", exclusive)
        return wrapped

    def _detail_wrapper(self, detail_name: str):
        return self._wrap_call("", detail=detail_name)

    def _runtime_y0_remap_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            item = self.current
            if item is None:
                return original(*args, **kwargs)
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                if self._audit_active:
                    self.record_detail("audit_state_remap_s", elapsed)
                else:
                    self.record_phase("wetted_domain_mapping_s", elapsed)
                    self.record_detail("wetted_domain_mapping_s", elapsed)
        return wrapped

    def _phase_detail_wrapper(self, phase_name: str, detail_name: str):
        def wrapper_factory(original):
            @functools.wraps(original)
            def wrapped(*args, **kwargs):
                is_post = phase_name == "post_solve_extraction_and_boundary_s"
                if is_post and self._post_solve_active > 0:
                    return original(*args, **kwargs)
                if is_post:
                    self._post_solve_active += 1
                started = time.perf_counter()
                try:
                    return original(*args, **kwargs)
                finally:
                    elapsed = time.perf_counter() - started
                    if is_post:
                        self._post_solve_active = max(0, self._post_solve_active - 1)
                    self.record_phase(phase_name, elapsed)
                    self.record_detail(detail_name, elapsed)
            return wrapped
        return wrapper_factory

    def _outer_only_phase_detail_wrapper(self, phase_name: str, detail_name: str):
        def wrapper_factory(original):
            @functools.wraps(original)
            def wrapped(*args, **kwargs):
                is_post = phase_name == "post_solve_extraction_and_boundary_s"
                if self.current is None or self._solve_stack or (is_post and self._post_solve_active > 0):
                    return original(*args, **kwargs)
                if is_post:
                    self._post_solve_active += 1
                started = time.perf_counter()
                try:
                    return original(*args, **kwargs)
                finally:
                    elapsed = time.perf_counter() - started
                    if is_post:
                        self._post_solve_active = max(0, self._post_solve_active - 1)
                    self.record_phase(phase_name, elapsed)
                    self.record_detail(detail_name, elapsed)
            return wrapped
        return wrapper_factory

    def _build_experiment_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            frame = self._solve_stack[-1] if self._solve_stack else None
            if self.current is not None:
                self.increment("build_for_experiment_count")
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                if frame is not None:
                    frame.build_s += elapsed
                else:
                    self.record_phase("solve_build_for_experiment_s", elapsed)
                if self.current is not None:
                    self.record_detail("build_for_experiment_wall_s", elapsed)
        return wrapped

    def _set_step_phase_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(instance, step, *args, **kwargs):
            result = original(instance, step, *args, **kwargs)
            if self.current is not None:
                self.current.step_phase = getattr(step, "description", None) or str(step)
            return result
        return wrapped

    def _simulation_solve_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            frame = _SolveFrame(started=time.perf_counter())
            self._solve_stack.append(frame)
            try:
                return original(*args, **kwargs)
            finally:
                wall = time.perf_counter() - frame.started
                if self._solve_stack and self._solve_stack[-1] is frame:
                    self._solve_stack.pop()
                breakdown = solve_exclusive_breakdown(
                    wall,
                    build_for_experiment_s=frame.build_s,
                    solver_setup_s=math.fsum((frame.full_setup_s, frame.ic_only_setup_s)),
                    consistent_ic_s=frame.consistent_s,
                    integration_s=frame.integration_s,
                )
                for phase in PHASE_NAMES:
                    if phase in breakdown:
                        self.record_phase(phase, breakdown[phase])
                if self.current is not None:
                    self.record_detail("solve_step_full_setup_s", frame.full_setup_s)
                    self.record_detail("solve_step_ic_only_setup_s", frame.ic_only_setup_s)
                    self.current.details["simulation_solve_wall_s"] += wall
                    self.current.details["integration_timer_missing_count"] += frame.integration_timer_missing
        return wrapped

    def _solver_setup_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            frame = self._solve_stack[-1] if self._solve_stack else None
            # Bound method signature: set_up(self, model, inputs=None, t_eval=None, ics_only=False)
            positional_ics_only = args[4] if len(args) > 4 else False
            ics_only = bool(kwargs.get("ics_only", positional_ics_only))
            if self.current is not None:
                self.increment("solver_setup_count")
                self.increment(
                    "solver_ic_only_setup_count" if ics_only else "solver_full_setup_count"
                )
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                if frame is not None:
                    frame.setup_s += elapsed
                    if ics_only:
                        frame.ic_only_setup_s += elapsed
                    else:
                        frame.full_setup_s += elapsed
        return wrapped

    def _consistent_ic_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            frame = self._solve_stack[-1] if self._solve_stack else None
            if self.current is not None:
                self.increment("consistent_ic_count")
            started = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = time.perf_counter() - started
                if frame is not None:
                    frame.consistent_s += elapsed
        return wrapped

    @staticmethod
    def _integration_timer_value(result: Any) -> float | None:
        solutions = result if isinstance(result, (list, tuple)) else [result]
        values = []
        for solution in solutions:
            timer = getattr(solution, "integration_time", None)
            value = getattr(timer, "value", None)
            if value is None:
                return None
            try:
                values.append(float(value))
            except (TypeError, ValueError):
                return None
        return math.fsum(values) if values else None

    def _integrate_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            frame = self._solve_stack[-1] if self._solve_stack else None
            result = original(*args, **kwargs)
            value = self._integration_timer_value(result)
            if frame is not None:
                if value is None:
                    frame.integration_timer_missing += 1
                else:
                    frame.integration_s += value
            return result
        return wrapped

    def _step_wrapper(self, original):
        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            item = self.current
            if item is None:
                return original(*args, **kwargs)
            frame = self._solve_stack[-1] if self._solve_stack else None
            integration_before = frame.integration_s if frame else 0.0
            setup_before = frame.setup_s if frame else 0.0
            consistent_before = frame.consistent_s if frame else 0.0
            buffer = io.StringIO()
            wrapper_started = time.perf_counter()
            error = None
            step_started = None
            step_finished = None
            try:
                with redirect_stdout(buffer):
                    step_started = time.perf_counter()
                    result = original(*args, **kwargs)
                    step_finished = time.perf_counter()
                return result
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                wrapper_finished = time.perf_counter()
                overhead_s = max(
                    0.0,
                    (step_started or wrapper_finished) - wrapper_started
                    + wrapper_finished - (step_finished or wrapper_finished),
                )
                self._stdout_capture_overhead_s += overhead_s
                item.details["stdout_capture_bookkeeping_s"] += overhead_s
                output = buffer.getvalue()
                self._captured_stdout_characters += len(output)
                item.step_attempts.append({
                    "phase": item.step_phase,
                    "stdout": output,
                    "failed": error is not None,
                    "failure": error,
                    "step_solve_wall_s": (
                        step_finished - step_started
                        if step_started is not None and step_finished is not None else None
                    ),
                    "integration_time_s": (
                        frame.integration_s - integration_before if frame is not None else None
                    ),
                    "solver_setup_s": (
                        frame.setup_s - setup_before if frame is not None else None
                    ),
                    "consistent_ic_s": (
                        frame.consistent_s - consistent_before if frame is not None else None
                    ),
                })
                self.increment("step_solve_count")
        return wrapped

    def __enter__(self) -> "RuntimeProfiler":
        global _ACTIVE_PROFILER
        if _ACTIVE_PROFILER is not None:
            raise RuntimeError("a runtime profiler is already active")
        _ACTIVE_PROFILER = self
        self._installed = True
        try:
            self._install_hooks()
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        global _ACTIVE_PROFILER
        for namespace, name, original in reversed(self._factory_globals_restore):
            namespace[name] = original
        self._factory_globals_restore.clear()
        for owner, name, had_own, original in reversed(self._restore):
            if had_own:
                setattr(owner, name, original)
            elif hasattr(owner, "__dict__") and name in owner.__dict__:
                delattr(owner, name)
        self._restore.clear()
        if _ACTIVE_PROFILER is self:
            _ACTIVE_PROFILER = None
        self._installed = False
