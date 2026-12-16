"""Endpoint-conditioned 11D SBI training-row factory.

What this module builds
-----------------------
One row is a ``(theta, x)`` pair for an endpoint-conditioned posterior:

* ``theta`` is the complete 11-dimensional sampling coordinate vector of an
  explicit candidate. It is used exactly as registered; no coordinate is
  frozen, clipped or replaced by a snapshot/posterior mean.
* ``x`` is the model-encoded RPT200 0.1C CC-CV discharge Q-V curve obtained
  from that candidate after :func:`cccv_simulation.endpoint_initial_state.
  build_endpoint_corrected_state` maps the saved native full-charge checkpoint
  with the explicit eps_s/theta projection.
* ``condition`` is the fixed native endpoint context (same cell/RPT/phase),
  the fixed log10 7D vector carried by the checkpoint (normally the interval
  posterior mean), the accessible-domain fraction, the explicit hidden-state/
  transfer hypotheses retained in the checkpoint boundary/handoff/mechanical
  LAM, and the native inventories *before* correction. The measured Q-V curve
  used to declare the endpoint condition is retained separately and is not a
  training observation.

Why a separate endpoint format instead of ``sbi_0p1c_*``
--------------------------------------------------------
The conventions that can be shared are shared verbatim: ``theta`` is the
registered 11-axis sampling vector, ``x`` is the row-major flattened 200D
``(100, 2)`` float32 encoding of the same CC-CV Q-V contract, splits are a
seeded 90/10 permutation over successful candidate IDs, and only completed
forward solves become rows while every attempt is retained by candidate ID.

The formats are not interchangeable because the endpoint dataset also carries
a per-row native-condition feature vector and a single fixed native context
that conditions the whole dataset. ``startpoint_training.load_frozen_dataset``
deliberately rejects this manifest status, so an endpoint dataset cannot be
mistaken for the independent-prior SBI_0.1C dataset. The endpoint dataset uses
caller-supplied explicit candidates rather than re-sampling the prior, and its
observation is a model forward from a corrected endpoint state rather than a
fresh uniform-state 0.1C discharge.

What is fake in tests
---------------------
The regression suite injects a fake state builder, forward factory and runner.
No PyBaMM model is solved there. This module never integrates a P2D model: the
caller supplies the RPT200 0.1C CC-CV runner and owns the actual solve.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
import json
import math
from numbers import Integral, Real
import os
from pathlib import Path
import shutil
import tempfile
import time
import traceback
from types import MappingProxyType
from typing import Any

import numpy as np

from data_processing.mj1_raw_qv import concatenate_cc_cv_discharge_steps
from identification_11d.endpoint_sbi import (
    ENDPOINT_OBSERVATION_CHANNELS,
    ENDPOINT_OBSERVATION_DTYPE,
    ENDPOINT_OBSERVATION_SHAPE,
    EndpointRPTCondition,
    build_endpoint_state_mapping_request,
    decode_endpoint_11d_candidate,
)
from data_processing.mj1_raw_qv import encode_qv, validate_output_root
from cccv_simulation.endpoint_initial_state import build_endpoint_corrected_state
from cccv_simulation.endpoint_state import (
    EndpointStateMappingRequest,
    EndpointStateProjectionInfeasible,
)


ENDPOINT_SBI_EXPERIMENT = "SBI_endpoint_conditioned"
ENDPOINT_SBI_DATASET_STATUS = "endpoint_conditioned_simulation_dataset_complete"
DEFAULT_RPT_CYCLE = 200
DEFAULT_VALIDATION_FRACTION = 0.1
FIXED_SEVEN_D_ROLE = "interval_posterior_mean"
OBSERVATION_POINTS = 100
NOMINAL_CAPACITY_AH = 3.5
LOWER_VOLTAGE_V = 2.5
UPPER_VOLTAGE_V = 4.2

NATIVE_INVENTORY_NAMES = (
    "negative_particles_mol",
    "positive_particles_mol",
    "planar_sei_mol",
    "crack_sei_mol",
    "plated_mol",
    "dead_mol",
    "electrolyte_lithium_mol",
)
SOURCE_IDENTITY_FEATURE_NAMES = (
    "material_volume_porosity_candidate",
    "positive_current_candidate",
)
_STATIC_CONDITION_FEATURE_NAMES = (
    "cell_id",
    "rpt_cycle",
    "model_time_s",
    "mechanical_lam_increment_mol",
    "sei_reference_thickness_m",
    "accessible_fraction",
    "soc_zero_anchor_available",
    "soc_zero_anchor_discharge_capacity_ah",
)
_SEVEN_D_FEATURE_NAMES = tuple(f"seven_d_log10_{index}" for index in range(7))
_NATIVE_INVENTORY_FEATURE_NAMES = tuple(
    f"native_inventory_{name}" for name in NATIVE_INVENTORY_NAMES
)
CONDITION_FEATURE_NAMES = (
    _STATIC_CONDITION_FEATURE_NAMES
    + _SEVEN_D_FEATURE_NAMES
    + _NATIVE_INVENTORY_FEATURE_NAMES
    + SOURCE_IDENTITY_FEATURE_NAMES
)

TERMINAL_STATUSES = frozenset(
    {"completed", "forward_failed", "state_mapping_failed", "configuration_error"}
)


class EndpointForwardFailure(RuntimeError):
    """One candidate's injected RPT200 0.1C forward runner did not complete."""

    def __init__(
        self,
        message: str,
        *,
        failure_detail: Mapping[str, Any] | None = None,
    ):
        super().__init__(message)
        self.failure_detail = (
            None if failure_detail is None else deepcopy(failure_detail)
        )


class EndpointSbiDatasetError(RuntimeError):
    """A configuration/mapping error stopped the dataset before publication."""

    def __init__(self, message: str, *, attempts: Sequence[Mapping[str, Any]]):
        super().__init__(message)
        self.attempts = tuple(attempts)


def _progress_json_value(value: Any) -> Any:
    """Convert row values to JSON, representing undefined numeric features as null."""
    if isinstance(value, np.ndarray):
        return _progress_json_value(value.tolist())
    if isinstance(value, np.generic):
        return _progress_json_value(value.item())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _progress_json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_progress_json_value(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


DEFAULT_CRASH_RECOVERY_SEMANTICS = "accepted_handoff_then_particle_projection"
ABRUPT_CRASH_ERROR_MESSAGE = (
    "native solver process terminated abruptly without terminal event (e.g. SIGSEGV)"
)


class EndpointSbiProgressLedger:
    """Durable per-candidate journal for one not-yet-published dataset target."""

    def __init__(self, output_root: str | Path):
        resolved_output, progress_root = self._resolve_roots(output_root)
        if resolved_output.exists() or resolved_output.is_symlink():
            raise FileExistsError(
                f"refusing existing endpoint SBI dataset output: {resolved_output}"
            )
        if progress_root.exists() or progress_root.is_symlink():
            raise FileExistsError(
                f"refusing existing endpoint SBI progress: {progress_root}"
            )

        resolved_output.parent.mkdir(parents=True, exist_ok=True)
        progress_root.mkdir(exist_ok=False)
        (progress_root / "README.md").write_text(
            "# Incomplete endpoint SBI dataset run\n\n"
            "`attempts.jsonl` records each candidate start and terminal result. Completed rows "
            "include the encoded Q-V and condition declaration; failures retain their traceback. "
            "The directory is kept after failure or process termination and is not resumed or "
            "retried automatically. The CLI removes this run's progress directory only after "
            "the final dataset files have been published and checked.\n",
            encoding="utf-8",
        )
        attempts_path = progress_root / "attempts.jsonl"
        stream = attempts_path.open("x", encoding="utf-8", buffering=1)
        self._init_common(
            output_root=resolved_output,
            progress_root=progress_root,
            attempts_path=attempts_path,
            stream=stream,
            recovered_mode=False,
        )
        self._append(
            {
                "event": "run_started",
                "output_root": self.output_root,
                "progress_root": self.progress_root,
            }
        )

    @staticmethod
    def _resolve_roots(output_root: str | Path) -> tuple[Path, Path]:
        resolved = Path(output_root).expanduser().resolve()
        return resolved, resolved.with_name(resolved.name + ".progress")

    def _init_common(
        self,
        *,
        output_root: Path,
        progress_root: Path,
        attempts_path: Path,
        stream: Any,
        recovered_mode: bool,
    ) -> None:
        self.output_root = output_root
        self.progress_root = progress_root
        self.attempts_path = attempts_path
        self._stream = stream
        self._closed = False
        self._started_ids: list[int] = []
        self._terminal_statuses: dict[int, str] = {}
        self._last_terminal_id: int | None = None
        self._recovered_mode = recovered_mode
        self.recovered_entries: dict[int, dict[str, Any]] = {}
        self.recovered_native_condition: dict[str, Any] | None = None
        self.recovered_condition_features: np.ndarray | None = None

    @classmethod
    def open_for_crash_recovery(
        cls,
        output_root: str | Path,
        *,
        default_initialization_semantics: str | None = DEFAULT_CRASH_RECOVERY_SEMANTICS,
    ) -> EndpointSbiProgressLedger:
        """Open an abrupt-crash `.progress` journal without retrying the crashed candidate."""
        resolved_output, progress_root = cls._resolve_roots(output_root)
        if resolved_output.exists() or resolved_output.is_symlink():
            raise FileExistsError(
                f"refusing existing endpoint SBI dataset output: {resolved_output}"
            )
        if not progress_root.is_dir():
            raise FileNotFoundError(
                f"missing endpoint SBI progress directory: {progress_root}"
            )
        attempts_path = progress_root / "attempts.jsonl"
        if not attempts_path.is_file():
            raise FileNotFoundError(
                f"missing endpoint SBI attempt ledger: {attempts_path}"
            )
        failure_report = progress_root / "failure_report.json"
        if failure_report.exists():
            raise RuntimeError(
                f"refusing crash recovery when {failure_report.name} exists in {progress_root}"
            )

        started_events: dict[int, dict[str, Any]] = {}
        started_ids: list[int] = []
        terminal_statuses: dict[int, str] = {}
        last_terminal_id: int | None = None
        recovered_entries: dict[int, dict[str, Any]] = {}
        observed_semantics: set[str] = set()
        recovered_native_condition: dict[str, Any] | None = None
        recovered_condition_features: np.ndarray | None = None

        raw_lines = [
            line
            for line in attempts_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not raw_lines:
            raise RuntimeError(f"empty endpoint SBI attempt ledger: {attempts_path}")

        for line in raw_lines:
            record = json.loads(line)
            event = record.get("event")
            if event == "run_failed":
                raise RuntimeError(
                    f"refusing crash recovery after run_failed event in {attempts_path}"
                )
            if event == "candidate_started":
                candidate_id = _nonnegative_int(record.get("candidate_id"), "candidate_id")
                if candidate_id in started_events:
                    raise RuntimeError(f"duplicate candidate_started for {candidate_id}")
                started_events[candidate_id] = record
                started_ids.append(candidate_id)
            elif event == "candidate_terminal":
                candidate_id = _nonnegative_int(record.get("candidate_id"), "candidate_id")
                status = str(record.get("status", ""))
                if candidate_id not in started_events:
                    raise RuntimeError(
                        f"candidate_terminal without candidate_started for {candidate_id}"
                    )
                if candidate_id in terminal_statuses:
                    raise RuntimeError(f"duplicate candidate_terminal for {candidate_id}")
                if status not in TERMINAL_STATUSES:
                    raise RuntimeError(f"nonterminal status {status!r} in ledger")
                attempt = dict(record.get("attempt") or {})
                semantics = attempt.get("initialization_semantics")
                if isinstance(semantics, str) and semantics:
                    observed_semantics.add(semantics)
                sample: EndpointSbiSample | None = None
                if status == "completed":
                    row = record.get("training_row")
                    if not isinstance(row, Mapping):
                        raise RuntimeError(
                            f"completed row {candidate_id} lacks training_row in {attempts_path}"
                        )
                    obs = np.asarray(row["observation_qv"], dtype=np.float32)
                    cond_feats = np.asarray(
                        [
                            math.nan if value is None else float(value)
                            for value in row["condition_features"]
                        ],
                        dtype=np.float64,
                    )
                    sample = EndpointSbiSample(
                        candidate_id=candidate_id,
                        sampling_coordinates_11d=row["sampling_coordinates_11d"],
                        physical_parameters_by_name=row["physical_parameters_by_name"],
                        observation_qv=obs,
                        condition_features=cond_feats,
                        diagnostics=row["diagnostics"],
                    )
                    row_native = row.get("native_condition")
                    if row_native is not None:
                        native_dict = dict(row_native)
                        if recovered_native_condition is None:
                            recovered_native_condition = native_dict
                            recovered_condition_features = cond_feats.copy()
                        elif native_dict != recovered_native_condition:
                            raise RuntimeError(
                                "recovered native_condition changed between completed rows"
                            )
                terminal_statuses[candidate_id] = status
                last_terminal_id = candidate_id
                recovered_entries[candidate_id] = {
                    "attempt": attempt,
                    "sample": sample,
                }

        unclosed = [cid for cid in started_ids if cid not in terminal_statuses]
        if len(unclosed) > 1:
            raise RuntimeError(
                f"cannot recover ledger with multiple unclosed starts: {unclosed}"
            )
        if len(unclosed) == 1 and unclosed[0] != started_ids[-1]:
            raise RuntimeError(
                f"unclosed candidate_started {unclosed[0]} is not trailing start {started_ids[-1]}"
            )

        stream = attempts_path.open("a", encoding="utf-8", buffering=1)
        ledger = cls.__new__(cls)
        ledger._init_common(
            output_root=resolved_output,
            progress_root=progress_root,
            attempts_path=attempts_path,
            stream=stream,
            recovered_mode=True,
        )
        ledger._started_ids = started_ids
        ledger._terminal_statuses = terminal_statuses
        ledger._last_terminal_id = last_terminal_id
        ledger.recovered_entries = recovered_entries
        ledger.recovered_native_condition = recovered_native_condition
        ledger.recovered_condition_features = recovered_condition_features

        closed_crashed_id: int | None = None
        if unclosed:
            closed_crashed_id = unclosed[0]
            started_rec = started_events[closed_crashed_id]
            inferred_semantics = (
                next(iter(observed_semantics))
                if len(observed_semantics) == 1
                else default_initialization_semantics
            )
            crash_attempt = {
                "candidate_id": closed_crashed_id,
                "status": "forward_failed",
                "sampling_coordinates_11d": list(started_rec["sampling_coordinates_11d"]),
                "physical_parameters_by_name": dict(
                    started_rec["physical_parameters_by_name"]
                ),
                "elapsed_s": None,
                "initialization_semantics": inferred_semantics,
                "error": ABRUPT_CRASH_ERROR_MESSAGE,
                "traceback": None,
            }
            ledger.candidate_terminal(
                crash_attempt,
                parameter_names=started_rec["sampling_coordinate_names"],
            )
            ledger.recovered_entries[closed_crashed_id] = {
                "attempt": crash_attempt,
                "sample": None,
            }

        ledger._append(
            {
                "event": "crash_recovery_resumed",
                "recovered_terminal_count": len(ledger._terminal_statuses),
                "recovered_completed_count": sum(
                    status == "completed" for status in ledger._terminal_statuses.values()
                ),
                "closed_crashed_candidate_id": closed_crashed_id,
            }
        )
        return ledger

    def _append(self, record: Mapping[str, Any]) -> None:
        if self._closed:
            raise RuntimeError("endpoint SBI progress ledger is closed")
        line = json.dumps(
            _progress_json_value(record),
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        )
        self._stream.write(line + "\n")
        self._stream.flush()
        os.fsync(self._stream.fileno())

    def record_context(self, context: Mapping[str, Any]) -> None:
        """Persist CLI inputs and the fixed native declaration before candidate work."""
        event = "recovery_context" if self._recovered_mode else "run_context"
        self._append({"event": event, "context": context})

    def candidate_started(
        self,
        candidate: EndpointSbiCandidate,
        *,
        parameter_names: Sequence[str],
    ) -> None:
        candidate_id = int(candidate.candidate_id)
        if candidate_id in self._started_ids:
            raise ValueError(f"candidate {candidate_id} was already started in this run")
        self._append(
            {
                "event": "candidate_started",
                "candidate_id": candidate_id,
                "sampling_coordinate_names": list(parameter_names),
                "sampling_coordinates_11d": list(candidate.sampling_coordinates_11d),
                "physical_parameters_by_name": dict(candidate.physical_parameters_by_name),
            }
        )
        self._started_ids.append(candidate_id)

    def candidate_terminal(
        self,
        attempt: Mapping[str, Any],
        *,
        parameter_names: Sequence[str],
        sample: EndpointSbiSample | None = None,
        native_condition: Mapping[str, Any] | None = None,
    ) -> None:
        candidate_id = _nonnegative_int(attempt.get("candidate_id"), "candidate_id")
        status = attempt.get("status")
        if candidate_id not in self._started_ids:
            raise ValueError(f"candidate {candidate_id} has no durable start event")
        if candidate_id in self._terminal_statuses:
            raise ValueError(f"candidate {candidate_id} already has a terminal event")
        if status not in TERMINAL_STATUSES:
            raise ValueError(f"candidate {candidate_id} has nonterminal status {status!r}")
        if status == "completed" and sample is None:
            raise ValueError("completed candidates must persist their encoded training row")

        record: dict[str, Any] = {
            "event": "candidate_terminal",
            "candidate_id": candidate_id,
            "status": status,
            "attempt": dict(attempt),
        }
        if sample is not None:
            record["training_row"] = {
                "candidate_id": int(sample.candidate_id),
                "sampling_coordinate_names": list(parameter_names),
                "sampling_coordinates_11d": list(sample.sampling_coordinates_11d),
                "physical_parameters_by_name": dict(sample.physical_parameters_by_name),
                "observation_qv_shape": list(sample.observation_qv.shape),
                "observation_qv_dtype": sample.observation_qv.dtype.name,
                "observation_qv": sample.observation_qv,
                "condition_feature_names": list(CONDITION_FEATURE_NAMES),
                "condition_features": sample.condition_features,
                "native_condition": native_condition,
                "diagnostics": dict(sample.diagnostics),
            }
        self._append(record)
        self._terminal_statuses[candidate_id] = str(status)
        self._last_terminal_id = candidate_id

    def record_failure(
        self,
        error: BaseException,
        *,
        traceback_text: str,
        attempts: Sequence[Mapping[str, Any]] = (),
    ) -> None:
        attempt_status_counts = Counter(
            str(attempt.get("status", "missing")) for attempt in attempts
        )
        initialization_semantics_values = []
        for attempt in attempts:
            value = attempt.get("initialization_semantics")
            if value is not None and value not in initialization_semantics_values:
                initialization_semantics_values.append(value)
        report = {
            "status": "failed",
            "output_root": self.output_root,
            "exception_type": type(error).__name__,
            "error": str(error),
            "traceback": traceback_text,
            "exception_attempt_record_count": len(attempts),
            "exception_attempt_status_counts": dict(sorted(attempt_status_counts.items())),
            "initialization_semantics": (
                initialization_semantics_values[0]
                if len(initialization_semantics_values) == 1
                else None
            ),
            "initialization_semantics_observed_values": initialization_semantics_values,
            "candidate_started_count": len(self._started_ids),
            "last_candidate_started_id": (
                self._started_ids[-1] if self._started_ids else None
            ),
            "candidate_terminal_count": len(self._terminal_statuses),
            "attempted_terminal_count": len(self._terminal_statuses),
            "last_candidate_terminal_id": self._last_terminal_id,
            "terminal_status_counts": dict(
                sorted(Counter(self._terminal_statuses.values()).items())
            ),
            "completed_count": sum(
                status == "completed" for status in self._terminal_statuses.values()
            ),
            "started_without_terminal_ids": [
                candidate_id
                for candidate_id in self._started_ids
                if candidate_id not in self._terminal_statuses
            ],
            "terminal_unknown_note": (
                "A started ID without a terminal ledger row has unknown final status; it is not a success."
            ),
            "attempt_ledger": self.attempts_path.name,
        }
        self._append(
            {
                "event": "run_failed",
                "exception_type": type(error).__name__,
                "error": str(error),
                "candidate_started_count": len(self._started_ids),
                "candidate_terminal_count": len(self._terminal_statuses),
            }
        )
        _write_json(self.progress_root / "failure_report.json", report)

    def publish_verified(self, *, expected_candidate_count: int) -> None:
        """Check the final dataset against the journal, then remove this run's staging."""
        expected = _positive_int(expected_candidate_count, "expected_candidate_count")
        manifest_path = self.output_root / "manifest.json"
        attempts_path = self.output_root / "attempts.json"
        samples_path = self.output_root / "completed_samples.npz"
        summary_path = self.output_root / "smoke_summary.json"
        if not all(path.is_file() for path in (manifest_path, attempts_path, samples_path, summary_path)):
            raise RuntimeError("published endpoint SBI dataset is missing required output files")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        attempts = json.loads(attempts_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            manifest.get("status") != ENDPOINT_SBI_DATASET_STATUS
            or manifest.get("candidate_count") != expected
            or len(attempts) != expected
            or summary.get("status") != "completed"
            or summary.get("candidate_count_generated") != expected
        ):
            raise RuntimeError("published endpoint SBI dataset counts or status do not verify")
        attempt_by_id = {
            _nonnegative_int(row.get("candidate_id"), "candidate_id"): row.get("status")
            for row in attempts
        }
        if len(attempt_by_id) != expected:
            raise RuntimeError("published attempts contain duplicate or missing candidate IDs")
        with np.load(samples_path, allow_pickle=False) as samples:
            completed_ids = [int(value) for value in samples["candidate_ids"].tolist()]
        expected_completed_ids = sorted(
            candidate_id
            for candidate_id, status in attempt_by_id.items()
            if status == "completed"
        )
        if sorted(completed_ids) != expected_completed_ids:
            raise RuntimeError("published sample IDs do not match completed attempt rows")
        if (
            summary.get("success_count") != len(expected_completed_ids)
            or manifest.get("completed_count") != len(expected_completed_ids)
        ):
            raise RuntimeError("published completed-row counts do not verify")

        ledger_path = self.attempts_path
        terminal_rows = []
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event.get("event") == "candidate_terminal":
                terminal_rows.append(event)
        ledger_statuses = {
            int(event["candidate_id"]): event["status"] for event in terminal_rows
        }
        if ledger_statuses != attempt_by_id or len(self._started_ids) != expected:
            raise RuntimeError("published attempts do not match the durable candidate ledger")

        self.close()
        shutil.rmtree(self.progress_root)

    def close(self) -> None:
        if self._closed:
            return
        self._stream.flush()
        os.fsync(self._stream.fileno())
        self._stream.close()
        self._closed = True


def _finite_real(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real value")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be a finite real value")
    return result


def _nonnegative_int(value: Any, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be a nonnegative integer")
    result = int(value)
    if result < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return result


def _positive_int(value: Any, name: str) -> int:
    result = _nonnegative_int(value, name)
    if result < 1:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _readonly_float_array(value: Any, *, name: str, shape: tuple[int, ...]) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float64).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if array.shape != shape:
        raise ValueError(f"{name} must have shape {shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


def _readonly_observation(value: Any, *, name: str) -> np.ndarray:
    try:
        array = np.asarray(value, dtype=np.float32).copy()
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a numeric array") from exc
    if array.shape != ENDPOINT_OBSERVATION_SHAPE:
        raise ValueError(f"{name} must have shape {ENDPOINT_OBSERVATION_SHAPE}")
    if array.dtype != ENDPOINT_OBSERVATION_DTYPE:
        raise ValueError(f"{name} must be float32")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


def _validate_observation_contract(config: Mapping[str, Any]) -> None:
    observation = config.get("observation")
    protocol = config.get("protocol")
    if not isinstance(observation, Mapping) or not isinstance(protocol, Mapping):
        raise ValueError("endpoint SBI requires the registered observation and protocol config")
    if (
        observation.get("points") != OBSERVATION_POINTS
        or observation.get("shape") != list(ENDPOINT_OBSERVATION_SHAPE)
        or observation.get("dtype") != ENDPOINT_OBSERVATION_DTYPE.name
        or tuple(observation.get("channels", ())) != tuple(ENDPOINT_OBSERVATION_CHANNELS)
        or observation.get("network_flattened_dimension") != 200
        or any(
            observation.get(key) is not False
            for key in ("time_reconstructed", "experimental_noise_added", "clipping")
        )
    ):
        raise ValueError("endpoint SBI requires the registered 100x2 float32 Q-V encoding")
    if (
        protocol.get("nominal_capacity_ah") != NOMINAL_CAPACITY_AH
        or protocol.get("lower_voltage_v") != LOWER_VOLTAGE_V
        or protocol.get("upper_voltage_v") != UPPER_VOLTAGE_V
        or protocol.get("mode") != "CC-CV"
    ):
        raise ValueError("endpoint SBI requires the registered nominal MJ1 CC-CV protocol")


@dataclass(frozen=True)
class EndpointSbiCandidate:
    """One explicit complete 11D candidate, sampling coordinates and physical values.

    ``physical_parameters_by_name`` must be produced by the registered decoder
    for ``sampling_coordinates_11d``. The dataset builder re-decodes the
    coordinates and rejects a mismatch; the physical values are retained as
    explicit row metadata, not re-derived at train time.
    """

    candidate_id: int
    sampling_coordinates_11d: tuple[float, ...]
    physical_parameters_by_name: Mapping[str, float]
    proposal_component_id: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "candidate_id", _nonnegative_int(self.candidate_id, "candidate_id")
        )
        if self.proposal_component_id is not None:
            object.__setattr__(
                self,
                "proposal_component_id",
                _nonnegative_int(self.proposal_component_id, "proposal_component_id"),
            )
        coordinates = tuple(
            _finite_real(value, "sampling_coordinates_11d")
            for value in self.sampling_coordinates_11d
        )
        if len(coordinates) != 11:
            raise ValueError("sampling_coordinates_11d must retain all eleven axes")
        if not isinstance(self.physical_parameters_by_name, Mapping):
            raise TypeError("physical_parameters_by_name must be a mapping")
        physical = {
            str(name): _finite_real(value, f"physical_parameters_by_name[{name!r}]")
            for name, value in self.physical_parameters_by_name.items()
        }
        if len(physical) != 11 or any(not name.strip() for name in physical):
            raise ValueError(
                "physical_parameters_by_name must contain all eleven registered physical values"
            )
        object.__setattr__(self, "sampling_coordinates_11d", coordinates)
        object.__setattr__(self, "physical_parameters_by_name", MappingProxyType(physical))


def build_endpoint_sbi_candidate(
    candidate_id: int,
    sampling_coordinates_11d: Sequence[float],
    *,
    prior_config: Mapping[str, Any],
    proposal_component_id: int | None = None,
) -> EndpointSbiCandidate:
    """Decode the registered 11D candidate and retain both coordinate forms."""
    decoded = decode_endpoint_11d_candidate(
        sampling_coordinates_11d, prior_config=prior_config
    )
    return EndpointSbiCandidate(
        candidate_id=candidate_id,
        sampling_coordinates_11d=decoded.sampling_coordinates_11d,
        physical_parameters_by_name=decoded.physical_parameters_by_name,
        proposal_component_id=proposal_component_id,
    )


def sample_p_phys_ocv_mixture(
    prior_config: Mapping[str, Any],
    count: int,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    tiers: Sequence[tuple[float | None, float]] = ((None, 0.2), (4.14, 0.3), (4.175, 0.5)),
    max_proposals_per_tier: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Sample a legal importance mixture inside the fixed p_phys domain (no box/domain mutation).

    Component 0 with ``ocv_floor is None`` draws uniformly from ``p_phys`` (preserving
    global prior support for ``atomic_proposal`` + combined loss); higher components
    oversample upper-OCV regions inside ``D_valid`` without clipping or solver bias.
    """
    from identification_11d.startpoint_prior import PHYSICAL_PRIOR, domain_diagnostics, validate_prior

    if not isinstance(prior_config, Mapping) or prior_config.get("prior", {}).get("kind") != PHYSICAL_PRIOR:
        raise ValueError("sample_p_phys_ocv_mixture requires the versioned physical prior")
    bounds = validate_prior(prior_config)
    n_samples = _positive_int(count, "count")
    if seed is not None and rng is not None:
        raise ValueError("provide seed or rng, not both")
    generator = np.random.default_rng(seed) if rng is None else rng
    if not isinstance(generator, np.random.Generator):
        raise ValueError("rng must be a NumPy Generator")
    if not tiers:
        raise ValueError("tiers must be non-empty")

    normalized_tiers: list[tuple[float | None, float]] = []
    weights: list[float] = []
    ocv_bounds = prior_config["prior"]["ocv_bounds_v"]
    v_low, v_high = float(ocv_bounds[0]), float(ocv_bounds[1])
    for index, entry in enumerate(tiers):
        if len(entry) != 2:
            raise ValueError(f"tiers[{index}] must be (ocv_floor_or_None, weight)")
        raw_floor, raw_weight = entry
        floor = None if raw_floor is None else _finite_real(raw_floor, f"tiers[{index}][0]")
        if floor is not None and not (v_low <= floor < v_high):
            raise ValueError(f"tiers[{index}] OCV floor {floor} must lie in [{v_low}, {v_high})")
        weight = _finite_real(raw_weight, f"tiers[{index}][1]")
        if weight <= 0.0:
            raise ValueError(f"tiers[{index}] weight must be positive")
        normalized_tiers.append((floor, weight))
        weights.append(weight)
    total_w = float(sum(weights))
    if not math.isclose(total_w, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"mixture tier weights must sum to 1.0, got {total_w}")
    probs = np.asarray(weights, dtype=np.float64) / total_w

    comp_ids = generator.choice(len(normalized_tiers), size=n_samples, p=probs).astype(np.int64)
    coords = np.empty((n_samples, 11), dtype=np.float64)
    component_reports: list[dict[str, Any]] = []
    total_proposals = 0

    for comp_idx, (ocv_floor, weight) in enumerate(normalized_tiers):
        target_rows = np.flatnonzero(comp_ids == comp_idx)
        n_target = int(target_rows.size)
        if n_target == 0:
            component_reports.append(
                {
                    "component_id": comp_idx,
                    "ocv_floor_v": ocv_floor,
                    "weight": weight,
                    "requested_count": 0,
                    "proposals_drawn": 0,
                    "accepted_count": 0,
                    "acceptance_fraction": None,
                }
            )
            continue
        budget = (
            _positive_int(max_proposals_per_tier, "max_proposals_per_tier")
            if max_proposals_per_tier is not None
            else max(250 * n_target, 100000)
        )
        drawn = 0
        accepted_chunks: list[np.ndarray] = []
        accepted_total = 0
        while drawn < budget and accepted_total < n_target:
            batch_size = min(8192, budget - drawn)
            proposals = generator.uniform(bounds[:, 0], bounds[:, 1], (batch_size, 11))
            diag = domain_diagnostics(proposals, prior_config)
            mask = diag["valid"]
            if ocv_floor is not None:
                mask = mask & (diag["ocv_v"] >= ocv_floor)
            accepted = proposals[mask]
            if accepted.size:
                accepted_chunks.append(accepted)
                accepted_total += int(accepted.shape[0])
            drawn += batch_size
        if accepted_total < n_target:
            raise ValueError(
                f"mixture tier {comp_idx} (ocv_floor={ocv_floor}) exhausted budget: "
                f"accepted {accepted_total}/{n_target} after {drawn} proposals"
            )
        coords[target_rows] = np.concatenate(accepted_chunks, axis=0)[:n_target]
        total_proposals += drawn
        component_reports.append(
            {
                "component_id": comp_idx,
                "ocv_floor_v": ocv_floor,
                "weight": weight,
                "requested_count": n_target,
                "proposals_drawn": drawn,
                "accepted_count": accepted_total,
                "acceptance_fraction": float(accepted_total / drawn),
            }
        )

    report = {
        "seed": seed,
        "requested_count": n_samples,
        "tiers": [[floor, weight] for floor, weight in normalized_tiers],
        "proposals_drawn": total_proposals,
        "components": component_reports,
        "solver_success_conditioned": False,
        "sampling": "mixture_importance_within_physical_prior_domain",
    }
    return coords, comp_ids, report


def _mj1_stoich_capacities_np(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute analytical MJ1 negative/positive stoichiometric capacities (Ah) from 11D coords."""
    from configs.cell_specs import lg_mj1_spec as mj1

    arr = np.asarray(coords, dtype=np.float64)
    scale_n = float(mj1.CS_MAX_N * mj1.L_N * mj1.AREA * mj1.FARADAY) / 3600.0
    scale_p = float(mj1.CS_MAX_P * mj1.L_P * mj1.AREA * mj1.FARADAY) / 3600.0
    qn = arr[..., 7] * arr[..., 9] * scale_n
    qp = arr[..., 8] * (float(mj1.THETA_P_MAX) - arr[..., 10]) * scale_p
    return qn, qp


def _normalize_stoich_bounds(raw: Any, name: str) -> list[float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 2:
        raise ValueError(f"{name} must be [low, high] or None")
    lo = _finite_real(raw[0], f"{name}[0]")
    hi = _finite_real(raw[1], f"{name}[1]")
    if lo < 0.0 or hi <= lo:
        raise ValueError(f"{name} requires 0 <= low < high, got [{lo}, {hi}]")
    return [float(lo), float(hi)]


def sample_p_phys_stoich_mixture(
    prior_config: Mapping[str, Any],
    count: int,
    *,
    seed: int | None = None,
    rng: np.random.Generator | None = None,
    tiers: Sequence[Mapping[str, Any]] = (
        {"ocv_floor_v": 4.145, "qn_bounds_ah": [2.85, 3.65], "qp_bounds_ah": [2.80, 3.60], "weight": 0.35},
        {"ocv_floor_v": 4.155, "qn_bounds_ah": [3.08, 3.46], "qp_bounds_ah": [3.04, 3.48], "weight": 0.65},
    ),
    max_proposals_per_tier: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Sample an analytical (OCV, Q_n, Q_p) importance mixture strictly inside p_phys."""
    from identification_11d.startpoint_prior import PHYSICAL_PRIOR, domain_diagnostics, validate_prior

    if not isinstance(prior_config, Mapping) or prior_config.get("prior", {}).get("kind") != PHYSICAL_PRIOR:
        raise ValueError("sample_p_phys_stoich_mixture requires the versioned physical prior")
    bounds = validate_prior(prior_config)
    n_samples = _positive_int(count, "count")
    if seed is not None and rng is not None:
        raise ValueError("provide seed or rng, not both")
    generator = np.random.default_rng(seed) if rng is None else rng
    if not isinstance(generator, np.random.Generator):
        raise ValueError("rng must be a NumPy Generator")
    if not tiers:
        raise ValueError("tiers must be non-empty")

    ocv_bounds = prior_config["prior"]["ocv_bounds_v"]
    v_low, v_high = float(ocv_bounds[0]), float(ocv_bounds[1])
    normalized_tiers: list[dict[str, Any]] = []
    weights: list[float] = []
    for index, entry in enumerate(tiers):
        if not isinstance(entry, Mapping):
            raise ValueError(f"tiers[{index}] must be a mapping")
        raw_floor = entry.get("ocv_floor_v")
        floor = None if raw_floor is None else _finite_real(raw_floor, f"tiers[{index}].ocv_floor_v")
        if floor is not None and not (v_low <= floor < v_high):
            raise ValueError(f"tiers[{index}].ocv_floor_v {floor} must lie in [{v_low}, {v_high})")
        qn_b = _normalize_stoich_bounds(entry.get("qn_bounds_ah"), f"tiers[{index}].qn_bounds_ah")
        qp_b = _normalize_stoich_bounds(entry.get("qp_bounds_ah"), f"tiers[{index}].qp_bounds_ah")
        weight = _finite_real(entry["weight"], f"tiers[{index}].weight")
        if weight <= 0.0:
            raise ValueError(f"tiers[{index}].weight must be positive")
        normalized_tiers.append(
            {
                "ocv_floor_v": floor,
                "qn_bounds_ah": qn_b,
                "qp_bounds_ah": qp_b,
                "weight": float(weight),
            }
        )
        weights.append(float(weight))
    total_w = float(sum(weights))
    if not math.isclose(total_w, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError(f"stoich mixture tier weights must sum to 1.0, got {total_w}")
    probs = np.asarray(weights, dtype=np.float64) / total_w

    comp_ids = generator.choice(len(normalized_tiers), size=n_samples, p=probs).astype(np.int64)
    coords = np.empty((n_samples, 11), dtype=np.float64)
    component_reports: list[dict[str, Any]] = []
    total_proposals = 0

    for comp_idx, tier in enumerate(normalized_tiers):
        target_rows = np.flatnonzero(comp_ids == comp_idx)
        n_target = int(target_rows.size)
        if n_target == 0:
            component_reports.append(
                {
                    "component_id": comp_idx,
                    **tier,
                    "requested_count": 0,
                    "proposals_drawn": 0,
                    "accepted_count": 0,
                    "acceptance_fraction": None,
                }
            )
            continue
        budget = (
            _positive_int(max_proposals_per_tier, "max_proposals_per_tier")
            if max_proposals_per_tier is not None
            else max(5000 * n_target, 2500000)
        )
        drawn = 0
        accepted_chunks: list[np.ndarray] = []
        accepted_total = 0
        ocv_floor = tier["ocv_floor_v"]
        qn_b = tier["qn_bounds_ah"]
        qp_b = tier["qp_bounds_ah"]
        while drawn < budget and accepted_total < n_target:
            batch_size = min(65536, budget - drawn)
            proposals = generator.uniform(bounds[:, 0], bounds[:, 1], (batch_size, 11))
            diag = domain_diagnostics(proposals, prior_config)
            mask = diag["valid"]
            if ocv_floor is not None:
                mask = mask & (diag["ocv_v"] >= ocv_floor)
            if qn_b is not None or qp_b is not None:
                qn, qp = _mj1_stoich_capacities_np(proposals)
                if qn_b is not None:
                    mask = mask & (qn >= qn_b[0]) & (qn <= qn_b[1])
                if qp_b is not None:
                    mask = mask & (qp >= qp_b[0]) & (qp <= qp_b[1])
            accepted = proposals[mask]
            if accepted.size:
                accepted_chunks.append(accepted)
                accepted_total += int(accepted.shape[0])
            drawn += batch_size
        if accepted_total < n_target:
            raise ValueError(
                f"stoich mixture tier {comp_idx} exhausted budget: "
                f"accepted {accepted_total}/{n_target} after {drawn} proposals"
            )
        coords[target_rows] = np.concatenate(accepted_chunks, axis=0)[:n_target]
        total_proposals += drawn
        component_reports.append(
            {
                "component_id": comp_idx,
                **tier,
                "requested_count": n_target,
                "proposals_drawn": drawn,
                "accepted_count": accepted_total,
                "acceptance_fraction": float(accepted_total / drawn),
            }
        )

    report = {
        "seed": seed,
        "requested_count": n_samples,
        "tiers": [dict(tier) for tier in normalized_tiers],
        "proposals_drawn": total_proposals,
        "components": component_reports,
        "solver_success_conditioned": False,
        "sampling": "stoich_mixture_importance_within_physical_prior_domain",
    }
    return coords, comp_ids, report


def _check_candidate_against_decoder(
    candidate: EndpointSbiCandidate, prior_config: Mapping[str, Any]
) -> tuple[str, ...]:
    decoded = decode_endpoint_11d_candidate(
        candidate.sampling_coordinates_11d, prior_config=prior_config
    )
    names = tuple(decoded.parameter_names)
    if set(candidate.physical_parameters_by_name) != set(names):
        raise ValueError(
            "candidate physical parameter names do not match the registered decoder"
        )
    for name in names:
        if candidate.physical_parameters_by_name[name] != decoded.physical_parameters_by_name[name]:
            raise ValueError(
                f"candidate physical value {name!r} does not match the registered decoder"
            )
    return names


@dataclass(frozen=True)
class EndpointRPTRunnerRequest:
    """Everything a caller-injected RPT200 0.1C CC-CV runner may need.

    The runner must start from ``corrected_state.solution`` (the t=0 native
    full-charge state after the explicit endpoint projection), run the RPT200
    0.1C CC-CV discharge, and return ``{"status": "completed",
    "step_results": [...]}`` where each step exposes
    ``discharge_capacity_ah`` and ``terminal_voltage_v``. It may raise
    :class:`EndpointForwardFailure` for solver or protocol failures. It must
    not retry, replace candidates or mutate the corrected state.
    """

    mapping_request: EndpointStateMappingRequest
    corrected_state: Any = field(repr=False)
    forward: Any = field(repr=False)
    candidate: EndpointSbiCandidate = field(repr=False)
    accessible_fraction: float
    rpt_cycle: int
    seven_d_log10_values: tuple[float, ...]
    corrected_state_inputs: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.mapping_request, EndpointStateMappingRequest):
            raise TypeError("mapping_request must be an EndpointStateMappingRequest")
        if self.corrected_state is None or self.forward is None:
            raise ValueError("corrected_state and forward are required")
        if not isinstance(self.candidate, EndpointSbiCandidate):
            raise TypeError("candidate must be an EndpointSbiCandidate")
        fraction = _finite_real(self.accessible_fraction, "accessible_fraction")
        if not 0.0 < fraction <= 1.0:
            raise ValueError("accessible_fraction must lie in (0, 1]")
        rpt_cycle = _positive_int(self.rpt_cycle, "rpt_cycle")
        seven_d = tuple(
            _finite_real(value, "seven_d_log10_values")
            for value in self.seven_d_log10_values
        )
        if len(seven_d) != 7:
            raise ValueError("seven_d_log10_values must contain all seven coordinates")
        if self.corrected_state_inputs is not None and not isinstance(
            self.corrected_state_inputs, Mapping
        ):
            raise TypeError("corrected_state_inputs must be a mapping or None")
        object.__setattr__(self, "accessible_fraction", fraction)
        object.__setattr__(self, "rpt_cycle", rpt_cycle)
        object.__setattr__(self, "seven_d_log10_values", seven_d)

    @property
    def candidate_id(self) -> int:
        return int(self.candidate.candidate_id)


@dataclass(frozen=True)
class EndpointSbiSample:
    """One successfully completed ``(theta, x)`` row plus its diagnostics."""

    candidate_id: int
    sampling_coordinates_11d: tuple[float, ...]
    physical_parameters_by_name: Mapping[str, float]
    observation_qv: np.ndarray = field(repr=False)
    condition_features: np.ndarray = field(repr=False)
    diagnostics: Mapping[str, Any] = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "candidate_id", _nonnegative_int(self.candidate_id, "candidate_id")
        )
        coordinates = tuple(
            _finite_real(value, "sampling_coordinates_11d")
            for value in self.sampling_coordinates_11d
        )
        if len(coordinates) != 11:
            raise ValueError("sampling_coordinates_11d must retain all eleven axes")
        if not isinstance(self.physical_parameters_by_name, Mapping):
            raise TypeError("physical_parameters_by_name must be a mapping")
        physical = {
            str(name): _finite_real(value, f"physical_parameters_by_name[{name!r}]")
            for name, value in self.physical_parameters_by_name.items()
        }
        features = np.asarray(self.condition_features, dtype=np.float64).copy()
        if features.shape != (len(CONDITION_FEATURE_NAMES),):
            raise ValueError("condition_features must match the registered feature vector")
        if np.isinf(features).any():
            raise ValueError("condition_features may be finite or NaN, never infinite")
        features.setflags(write=False)
        if not isinstance(self.diagnostics, Mapping):
            raise TypeError("diagnostics must be a mapping")
        object.__setattr__(self, "sampling_coordinates_11d", coordinates)
        object.__setattr__(self, "physical_parameters_by_name", MappingProxyType(physical))
        object.__setattr__(
            self, "observation_qv", _readonly_observation(self.observation_qv, name="observation_qv")
        )
        object.__setattr__(self, "condition_features", features)
        object.__setattr__(self, "diagnostics", MappingProxyType(deepcopy(dict(self.diagnostics))))


def _condition_feature_values(
    *,
    context: Any,
    accessible_fraction: float,
    inventories_before: Mapping[str, float],
) -> np.ndarray:
    missing = [name for name in NATIVE_INVENTORY_NAMES if name not in inventories_before]
    if missing:
        raise ValueError(f"corrected state lacks native inventories: {missing}")
    anchor = context.soc_zero_anchor_discharge_capacity_ah
    provenance = context.source_state_provenance
    flags = []
    for name in SOURCE_IDENTITY_FEATURE_NAMES:
        if name not in provenance:
            flags.append(math.nan)
            continue
        value = provenance[name]
        if type(value) is not bool:
            raise ValueError(f"native source identity {name!r} must be a bool")
        flags.append(float(value))
    values = [
        float(context.cell_id),
        float(context.rpt_cycle),
        float(context.model_time_s),
        float(context.mechanical_lam_increment_mol),
        float(context.sei_reference_thickness_m),
        float(accessible_fraction),
        0.0 if anchor is None else 1.0,
        math.nan if anchor is None else float(anchor),
        *[float(value) for value in context.seven_d_log10_values],
        *[float(inventories_before[name]) for name in NATIVE_INVENTORY_NAMES],
        *flags,
    ]
    if len(values) != len(CONDITION_FEATURE_NAMES):
        raise ValueError("native-condition feature layout changed")
    return np.asarray(values, dtype=np.float64)


def _native_condition_record(
    *,
    context: Any,
    accessible_fraction: float,
    seven_d_role: str,
    rpt_cycle: int,
    inventories_before: Mapping[str, float],
) -> dict[str, Any]:
    anchor = context.soc_zero_anchor_discharge_capacity_ah
    provenance = context.source_state_provenance
    return {
        "cell_id": int(context.cell_id),
        "rpt_cycle": int(context.rpt_cycle),
        "source_phase": context.source_phase,
        "source_status": context.source_status,
        "source_member": context.source_member,
        "model_time_s": float(context.model_time_s),
        "soc_zero_anchor_discharge_capacity_ah": (
            None if anchor is None else float(anchor)
        ),
        "mechanical_lam_increment_mol": float(context.mechanical_lam_increment_mol),
        "sei_reference_thickness_m": float(context.sei_reference_thickness_m),
        "seven_d_log10_values": [float(value) for value in context.seven_d_log10_values],
        "seven_d_role": seven_d_role,
        "accessible_fraction": float(accessible_fraction),
        "forward_rpt_cycle": int(rpt_cycle),
        "native_inventories_before": {
            name: float(inventories_before[name]) for name in NATIVE_INVENTORY_NAMES
        },
        "material_volume_porosity_candidate": provenance.get(
            "material_volume_porosity_candidate"
        ),
        "positive_current_candidate": provenance.get("positive_current_candidate"),
        "state_phase": (
            "pre_0.1C_full_discharge" if anchor is None else "post_discharge_anchored"
        ),
        "hidden_state_hypothesis": (
            "checkpoint boundary, pending handoff and mechanical LAM are retained as "
            "explicit transfer hypotheses; they are not reidentified from RPT200"
        ),
        "source_identity_verified": False,
        "measured_q0_event_verified": False,
    }


def _encode_model_observation(
    step_results: Any, config: Mapping[str, Any]
) -> tuple[np.ndarray, dict[str, Any]]:
    if step_results is None or isinstance(step_results, (str, bytes)):
        raise ValueError("runner step_results must be a sequence of CC-CV steps")
    capacity, voltage, concatenation = concatenate_cc_cv_discharge_steps(step_results)
    capacity = np.asarray(capacity, dtype=np.float64)
    voltage = np.asarray(voltage, dtype=np.float64)
    capacity = capacity - capacity[0]
    if capacity[0] != 0.0 or capacity[-1] <= 0.0 or np.any(np.diff(capacity) <= 0):
        raise ValueError("endpoint RPT discharge capacity must start at zero and increase")
    observation = np.asarray(encode_qv(capacity, voltage, config), dtype=np.float32)
    if (
        observation.shape != ENDPOINT_OBSERVATION_SHAPE
        or observation.dtype != ENDPOINT_OBSERVATION_DTYPE
        or not np.isfinite(observation).all()
    ):
        raise ValueError("encoded model observation violates the registered Q-V contract")
    return observation, dict(concatenation)


def _attempt_record(
    candidate: EndpointSbiCandidate, *, status: str, elapsed_s: float
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "candidate_id": int(candidate.candidate_id),
        "status": status,
        "sampling_coordinates_11d": list(candidate.sampling_coordinates_11d),
        "physical_parameters_by_name": dict(candidate.physical_parameters_by_name),
        "elapsed_s": float(elapsed_s),
    }
    if candidate.proposal_component_id is not None:
        record["proposal_component_id"] = int(candidate.proposal_component_id)
    return record


def _candidate_sort_key(candidate: EndpointSbiCandidate) -> int:
    return int(candidate.candidate_id)


@dataclass(frozen=True)
class EndpointSbiDataset:
    """Success-only endpoint-conditioned rows plus all attempts and the fixed condition."""

    candidate_ids: np.ndarray = field(repr=False)
    sampling_coordinates: np.ndarray = field(repr=False)
    physical_parameters: np.ndarray = field(repr=False)
    parameter_names: tuple[str, ...]
    observations: np.ndarray = field(repr=False)
    condition_features: np.ndarray = field(repr=False)
    condition_feature_names: tuple[str, ...]
    native_condition: Mapping[str, Any] = field(repr=False)
    measured_condition_qv: np.ndarray = field(repr=False)
    train_ids: np.ndarray = field(repr=False)
    validation_ids: np.ndarray = field(repr=False)
    attempts: tuple[Mapping[str, Any], ...] = field(repr=False)
    diagnostics: tuple[Mapping[str, Any], ...] = field(repr=False)
    metadata: Mapping[str, Any] = field(repr=False)

    def __post_init__(self) -> None:
        candidate_ids = np.asarray(self.candidate_ids, dtype=np.int64).copy()
        if candidate_ids.ndim != 1 or candidate_ids.size < 1:
            raise ValueError("candidate_ids must be a non-empty one-dimensional array")
        if np.any(np.diff(candidate_ids) <= 0):
            raise ValueError("candidate_ids must be strictly increasing")
        count = candidate_ids.size

        sampling = _readonly_float_array(
            self.sampling_coordinates, name="sampling_coordinates", shape=(count, 11)
        )
        physical = _readonly_float_array(
            self.physical_parameters, name="physical_parameters", shape=(count, 11)
        )
        observations = np.asarray(self.observations, dtype=np.float32).copy()
        if observations.shape != (count, *ENDPOINT_OBSERVATION_SHAPE):
            raise ValueError("observations must be (N, 100, 2) float32")
        if observations.dtype != ENDPOINT_OBSERVATION_DTYPE or not np.isfinite(observations).all():
            raise ValueError("observations must be finite float32")
        observations.setflags(write=False)

        names = tuple(self.parameter_names)
        if len(names) != 11 or len(set(names)) != 11 or any(not name.strip() for name in names):
            raise ValueError("parameter_names must name all eleven unique coordinates")
        feature_names = tuple(self.condition_feature_names)
        if feature_names != CONDITION_FEATURE_NAMES:
            raise ValueError("condition_feature_names do not match the registered layout")
        features = np.asarray(self.condition_features, dtype=np.float64).copy()
        if features.shape != (count, len(CONDITION_FEATURE_NAMES)):
            raise ValueError("condition_features must be (N, C)")
        if np.isinf(features).any():
            raise ValueError("condition_features may be finite or NaN, never infinite")
        features.setflags(write=False)

        if not isinstance(self.native_condition, Mapping):
            raise TypeError("native_condition must be a mapping")
        measured = _readonly_observation(
            self.measured_condition_qv, name="measured_condition_qv"
        )
        _validate_split(self.train_ids, self.validation_ids, candidate_ids)
        attempts = tuple(dict(item) for item in self.attempts)
        for attempt in attempts:
            if not isinstance(attempt, Mapping):
                raise TypeError("attempts must be mappings")
            if attempt.get("status") not in TERMINAL_STATUSES:
                raise ValueError("attempt status is not terminal")
        completed = {
            int(attempt["candidate_id"])
            for attempt in attempts
            if attempt.get("status") == "completed"
        }
        if completed != set(int(value) for value in candidate_ids):
            raise ValueError("completed attempts must match the successful candidate IDs")
        diagnostics = tuple(dict(item) for item in self.diagnostics)
        if len(diagnostics) != count:
            raise ValueError("diagnostics must align with the successful rows")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")
        if self.metadata.get("status") != ENDPOINT_SBI_DATASET_STATUS:
            raise ValueError("metadata does not declare the endpoint SBI dataset status")
        if self.metadata.get("experiment") != ENDPOINT_SBI_EXPERIMENT:
            raise ValueError("metadata does not declare the endpoint SBI experiment")

        object.__setattr__(self, "candidate_ids", candidate_ids)
        object.__setattr__(self, "sampling_coordinates", sampling)
        object.__setattr__(self, "physical_parameters", physical)
        object.__setattr__(self, "observations", observations)
        object.__setattr__(self, "condition_features", features)
        object.__setattr__(self, "parameter_names", names)
        object.__setattr__(self, "condition_feature_names", feature_names)
        object.__setattr__(
            self, "native_condition", MappingProxyType(deepcopy(dict(self.native_condition)))
        )
        object.__setattr__(self, "measured_condition_qv", measured)
        object.__setattr__(self, "attempts", attempts)
        object.__setattr__(
            self,
            "diagnostics",
            tuple(MappingProxyType(deepcopy(item)) for item in diagnostics),
        )
        object.__setattr__(
            self, "metadata", MappingProxyType(deepcopy(dict(self.metadata)))
        )

    @property
    def success_count(self) -> int:
        return int(self.candidate_ids.size)

    @property
    def train_count(self) -> int:
        return int(self.train_ids.size)

    @property
    def validation_count(self) -> int:
        return int(self.validation_ids.size)

    def flattened_observations(self) -> np.ndarray:
        return np.ascontiguousarray(
            self.observations.reshape(self.success_count, -1), dtype=np.float32
        )

    def train_rows(self) -> np.ndarray:
        return _map_ids_to_rows(self.candidate_ids, self.train_ids)

    def validation_rows(self) -> np.ndarray:
        return _map_ids_to_rows(self.candidate_ids, self.validation_ids)


def _validate_split(
    train_ids: Any, validation_ids: Any, candidate_ids: np.ndarray
) -> None:
    train = np.asarray(train_ids, dtype=np.int64)
    validation = np.asarray(validation_ids, dtype=np.int64)
    for name, values in (("train_ids", train), ("validation_ids", validation)):
        if values.ndim != 1 or values.dtype != np.int64:
            raise ValueError(f"{name} must be a one-dimensional int64 array")
        if len(np.unique(values)) != values.size:
            raise ValueError(f"{name} contains duplicate candidate IDs")
    if np.intersect1d(train, validation).size:
        raise ValueError("train and validation candidate IDs overlap")
    if not np.array_equal(np.sort(np.concatenate((train, validation))), candidate_ids):
        raise ValueError("train and validation IDs must partition the successful candidates")


def _map_ids_to_rows(candidate_ids: np.ndarray, ids: Any) -> np.ndarray:
    values = np.asarray(ids, dtype=np.int64)
    rows = np.searchsorted(candidate_ids, values)
    if np.any(rows >= candidate_ids.size) or not np.array_equal(candidate_ids[rows], values):
        raise ValueError("candidate IDs are not present in this dataset")
    return rows.astype(np.int64)


def build_endpoint_sbi_dataset(
    condition: EndpointRPTCondition,
    candidates: Sequence[EndpointSbiCandidate],
    *,
    prior_config: Mapping[str, Any],
    forward_factory: Callable[[EndpointSbiCandidate], Any],
    runner: Callable[[EndpointRPTRunnerRequest], Mapping[str, Any]],
    accessible_fraction: float,
    corrected_state_inputs: Mapping[str, Any] | None = None,
    seven_d_role: str = FIXED_SEVEN_D_ROLE,
    rpt_cycle: int = DEFAULT_RPT_CYCLE,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    split_seed: int = 0,
    progress_ledger: EndpointSbiProgressLedger | None = None,
) -> EndpointSbiDataset:
    """Build success-only endpoint-conditioned rows from explicit 11D candidates.

    ``forward_factory(candidate)`` must return the target forward whose
    ``parameter_values`` carry that candidate's physical 11D values and the
    fixed 7D/hidden-state hypotheses. ``runner(request)`` executes the RPT200
    0.1C CC-CV discharge from the corrected state. No retry or failure
    replacement is performed; every attempt is retained.
    """
    if not isinstance(condition, EndpointRPTCondition):
        raise TypeError("condition must be an EndpointRPTCondition")
    if not isinstance(prior_config, Mapping):
        raise TypeError("prior_config must be a mapping")
    _validate_observation_contract(prior_config)
    if not callable(forward_factory):
        raise TypeError("forward_factory must be callable")
    if not callable(runner):
        raise TypeError("runner must be callable")
    fraction = _finite_real(accessible_fraction, "accessible_fraction")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("accessible_fraction must lie in (0, 1]")
    rpt = _positive_int(rpt_cycle, "rpt_cycle")
    _nonnegative_int(split_seed, "split_seed")
    if isinstance(validation_fraction, (bool, np.bool_)) or not isinstance(
        validation_fraction, Real
    ):
        raise ValueError("validation_fraction must be the registered 0.1")
    if float(validation_fraction) != DEFAULT_VALIDATION_FRACTION:
        raise ValueError("endpoint SBI reuses the confirmed 90/10 split")
    if corrected_state_inputs is not None and not isinstance(corrected_state_inputs, Mapping):
        raise TypeError("corrected_state_inputs must be a mapping or None")
    if not isinstance(seven_d_role, str) or not seven_d_role.strip():
        raise ValueError("seven_d_role must identify the fixed 7D declaration")

    candidate_list = list(candidates)
    if not candidate_list:
        raise ValueError("at least one explicit 11D candidate is required")
    seen: set[int] = set()
    parameter_names: tuple[str, ...] | None = None
    for candidate in candidate_list:
        if not isinstance(candidate, EndpointSbiCandidate):
            raise TypeError("candidates must be EndpointSbiCandidate instances")
        if candidate.candidate_id in seen:
            raise ValueError("candidate IDs must be unique")
        seen.add(candidate.candidate_id)
        names = _check_candidate_against_decoder(candidate, prior_config)
        if parameter_names is None:
            parameter_names = names
        elif names != parameter_names:
            raise ValueError("candidate parameter axis order changed between rows")
    assert parameter_names is not None

    context = condition.native_context
    seven_d = tuple(
        _finite_real(value, "seven_d_log10_values")
        for value in context.seven_d_log10_values
    )
    if len(seven_d) != 7:
        raise ValueError("native endpoint context must carry all seven 7D coordinates")

    samples: list[EndpointSbiSample] = []
    diagnostics: list[Mapping[str, Any]] = []
    attempts: list[dict[str, Any]] = []
    native_condition: dict[str, Any] | None = None
    condition_feature_template: np.ndarray | None = None

    recovered_entries: Mapping[int, Mapping[str, Any]] = {}
    if progress_ledger is not None and getattr(progress_ledger, "recovered_entries", None):
        recovered_entries = progress_ledger.recovered_entries
        candidate_by_id = {candidate.candidate_id: candidate for candidate in candidate_list}
        for cid, recovered in recovered_entries.items():
            target = candidate_by_id.get(cid)
            if target is None:
                raise EndpointSbiDatasetError(
                    f"recovered candidate {cid} is absent from candidate list",
                    attempts=attempts,
                )
            rec_attempt = recovered["attempt"]
            if (
                tuple(float(v) for v in rec_attempt["sampling_coordinates_11d"])
                != target.sampling_coordinates_11d
                or {
                    str(k): float(v)
                    for k, v in rec_attempt["physical_parameters_by_name"].items()
                }
                != dict(target.physical_parameters_by_name)
            ):
                raise EndpointSbiDatasetError(
                    f"recovered candidate {cid} coordinates differ from candidate list",
                    attempts=attempts,
                )
        if getattr(progress_ledger, "recovered_native_condition", None) is not None:
            native_condition = dict(progress_ledger.recovered_native_condition)
            condition_feature_template = np.array(
                progress_ledger.recovered_condition_features, dtype=np.float64, copy=True
            )

    def record_attempt(
        attempt: dict[str, Any], *, sample: EndpointSbiSample | None = None
    ) -> None:
        attempts.append(attempt)
        if progress_ledger is not None:
            progress_ledger.candidate_terminal(
                attempt,
                parameter_names=parameter_names,
                sample=sample,
                native_condition=native_condition,
            )

    for candidate in candidate_list:
        recovered_entry = recovered_entries.get(candidate.candidate_id)
        if recovered_entry is not None:
            attempts.append(dict(recovered_entry["attempt"]))
            recovered_sample = recovered_entry.get("sample")
            if recovered_sample is not None:
                samples.append(recovered_sample)
                diagnostics.append(recovered_sample.diagnostics)
            continue
        if progress_ledger is not None:
            progress_ledger.candidate_started(
                candidate, parameter_names=parameter_names
            )
        started = time.perf_counter()
        attempt = _attempt_record(candidate, status="pending", elapsed_s=0.0)
        try:
            forward = forward_factory(candidate)
            request = build_endpoint_state_mapping_request(
                condition,
                candidate.sampling_coordinates_11d,
                prior_config=prior_config,
            )
        except Exception as exc:  # configuration/interface error: stop before publication
            attempt.update(
                status="configuration_error",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            record_attempt(attempt)
            raise EndpointSbiDatasetError(
                "endpoint SBI candidate setup failed; dataset not published", attempts=attempts
            ) from exc

        try:
            corrected = build_endpoint_corrected_state(
                request,
                forward=forward,
                accessible_fraction=fraction,
                inputs=corrected_state_inputs,
                seven_d_role=seven_d_role,
            )
        except EndpointStateProjectionInfeasible as exc:
            attempt.update(
                status="state_mapping_failed",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            record_attempt(attempt)
            continue
        except Exception as exc:
            attempt.update(
                status="configuration_error",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            record_attempt(attempt)
            raise EndpointSbiDatasetError(
                "endpoint state mapping failed; dataset not published", attempts=attempts
            ) from exc

        corrected_provenance = getattr(corrected, "provenance", None)
        if isinstance(corrected_provenance, Mapping) and "initialization_semantics" in corrected_provenance:
            attempt["initialization_semantics"] = corrected_provenance[
                "initialization_semantics"
            ]
        corrected_diagnostics = _corrected_state_diagnostics(corrected)
        attempt["corrected_state_t0_summary"] = corrected_diagnostics

        runner_request = EndpointRPTRunnerRequest(
            mapping_request=request,
            corrected_state=corrected,
            forward=forward,
            candidate=candidate,
            accessible_fraction=fraction,
            rpt_cycle=rpt,
            seven_d_log10_values=seven_d,
            corrected_state_inputs=corrected_state_inputs,
        )
        try:
            result = runner(runner_request)
        except EndpointForwardFailure as exc:
            attempt.update(
                status="forward_failed",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            if exc.failure_detail is not None:
                attempt["failure_detail"] = exc.failure_detail
            attempt["elapsed_s"] = time.perf_counter() - started
            record_attempt(attempt)
            continue
        except Exception as exc:
            attempt.update(
                status="configuration_error",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            record_attempt(attempt)
            raise EndpointSbiDatasetError(
                "injected endpoint RPT runner raised a configuration error", attempts=attempts
            ) from exc

        if not isinstance(result, Mapping):
            attempt.update(
                status="configuration_error",
                error="injected endpoint RPT runner must return a mapping",
                traceback=None,
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            record_attempt(attempt)
            raise EndpointSbiDatasetError(
                "injected endpoint RPT runner returned a non-mapping result", attempts=attempts
            )
        runner_diagnostics = result.get("diagnostics")
        initialization_semantics = result.get("initialization_semantics")
        if initialization_semantics is None and isinstance(runner_diagnostics, Mapping):
            initialization_semantics = runner_diagnostics.get("initialization_semantics")
        if initialization_semantics is not None:
            attempt["initialization_semantics"] = initialization_semantics
        if result.get("status") != "completed":
            attempt.update(
                status="forward_failed",
                error=str(
                    result.get(
                        "failure_message",
                        "injected endpoint RPT runner reported a non-completed status",
                    )
                ),
                traceback=None,
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            record_attempt(attempt)
            continue
        if "step_results" not in result:
            attempt.update(
                status="configuration_error",
                error="injected endpoint RPT runner result lacks step_results",
                traceback=None,
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            record_attempt(attempt)
            raise EndpointSbiDatasetError(
                "injected endpoint RPT runner result has no step_results", attempts=attempts
            )

        try:
            observation, concatenation = _encode_model_observation(
                result["step_results"], prior_config
            )
        except Exception as exc:
            attempt.update(
                status="forward_failed",
                error=f"invalid model Q-V: {exc}",
                traceback=traceback.format_exc(),
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            record_attempt(attempt)
            continue

        inventories_before = getattr(corrected, "inventories_before", None)
        if not isinstance(inventories_before, Mapping):
            attempt.update(
                status="configuration_error",
                error="corrected state must expose native inventories_before",
                traceback=None,
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            record_attempt(attempt)
            raise EndpointSbiDatasetError(
                "corrected state lacks native inventories", attempts=attempts
            )
        try:
            features = _condition_feature_values(
                context=context,
                accessible_fraction=fraction,
                inventories_before=inventories_before,
            )
            record = _native_condition_record(
                context=context,
                accessible_fraction=fraction,
                seven_d_role=seven_d_role,
                rpt_cycle=rpt,
                inventories_before=inventories_before,
            )
        except Exception as exc:
            attempt.update(
                status="configuration_error",
                error=str(exc),
                traceback=traceback.format_exc(),
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            record_attempt(attempt)
            raise EndpointSbiDatasetError(
                "native endpoint condition features are invalid", attempts=attempts
            ) from exc
        if native_condition is None:
            native_condition = record
            condition_feature_template = features
        elif record != native_condition:
            attempt.update(
                status="configuration_error",
                error="native endpoint condition changed between candidates",
                traceback=None,
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            record_attempt(attempt)
            raise EndpointSbiDatasetError(
                "one endpoint dataset must have one fixed native condition", attempts=attempts
            )
        assert condition_feature_template is not None

        runner_diagnostics = result.get("diagnostics") or {}
        if not isinstance(runner_diagnostics, Mapping):
            attempt.update(
                status="configuration_error",
                error="runner diagnostics must be a mapping",
                traceback=None,
            )
            attempt["elapsed_s"] = time.perf_counter() - started
            record_attempt(attempt)
            raise EndpointSbiDatasetError(
                "runner diagnostics must be a mapping", attempts=attempts
            )
        sample_diagnostics = {
            "initialization_semantics": attempt.get("initialization_semantics"),
            "corrected_state": corrected_diagnostics,
            "cc_cv_concatenation": concatenation,
            "runner_diagnostics": dict(runner_diagnostics),
        }
        if candidate.proposal_component_id is not None:
            sample_diagnostics["proposal_component_id"] = int(candidate.proposal_component_id)
        sample = EndpointSbiSample(
            candidate_id=candidate.candidate_id,
            sampling_coordinates_11d=candidate.sampling_coordinates_11d,
            physical_parameters_by_name=candidate.physical_parameters_by_name,
            observation_qv=observation,
            condition_features=condition_feature_template.copy(),
            diagnostics=sample_diagnostics,
        )
        samples.append(sample)
        diagnostics.append(sample_diagnostics)
        attempt.update(status="completed", diagnostics=dict(runner_diagnostics))
        attempt["elapsed_s"] = time.perf_counter() - started
        record_attempt(attempt, sample=sample)

    if not samples or native_condition is None or condition_feature_template is None:
        raise EndpointSbiDatasetError(
            "no endpoint SBI candidate completed; no training dataset exists",
            attempts=attempts,
        )

    order = sorted(range(len(samples)), key=lambda index: _candidate_sort_key(samples[index]))
    samples = [samples[index] for index in order]
    diagnostics = [diagnostics[index] for index in order]

    candidate_ids = np.asarray([sample.candidate_id for sample in samples], dtype=np.int64)
    sampling_coordinates = np.asarray(
        [sample.sampling_coordinates_11d for sample in samples], dtype=np.float64
    )
    physical_parameters = np.asarray(
        [
            [sample.physical_parameters_by_name[name] for name in parameter_names]
            for sample in samples
        ],
        dtype=np.float64,
    )
    observations = np.asarray(
        [sample.observation_qv for sample in samples], dtype=np.float32
    ).reshape(-1, *ENDPOINT_OBSERVATION_SHAPE)
    condition_features = np.asarray(
        [sample.condition_features for sample in samples], dtype=np.float64
    )
    diagnostics_array = tuple(sample.diagnostics for sample in samples)

    permutation = np.random.default_rng(int(split_seed)).permutation(candidate_ids)
    train_count = 9 * int(candidate_ids.size) // 10
    train_ids = np.asarray(permutation[:train_count], dtype=np.int64)
    validation_ids = np.asarray(permutation[train_count:], dtype=np.int64)

    statuses = [attempt["status"] for attempt in attempts]
    semantics_values = [
        item.get("initialization_semantics") for item in diagnostics_array
    ]
    known_semantics = [value for value in semantics_values if value is not None]
    initialization_semantics = (
        known_semantics[0]
        if known_semantics
        and len(known_semantics) == len(semantics_values)
        and all(value == known_semantics[0] for value in known_semantics)
        else None
    )
    metadata = {
        "experiment": ENDPOINT_SBI_EXPERIMENT,
        "dataset_role": "Joule-adapted",
        "status": ENDPOINT_SBI_DATASET_STATUS,
        "initialization_semantics": initialization_semantics,
        "candidate_count": len(candidate_list),
        "completed_count": len(samples),
        "forward_failed_count": statuses.count("forward_failed"),
        "state_mapping_failed_count": statuses.count("state_mapping_failed"),
        "configuration_error_count": statuses.count("configuration_error"),
        "parameter_names": list(parameter_names),
        "coordinate_log10_flags": [
            bool(item["log10"]) for item in prior_config["prior"]["parameters"]
        ],
        "coordinate_semantics": (
            "theta is the registered 11D sampling vector, never decoded to physical "
            "units at train time; physical_parameters is the explicit decoded metadata"
        ),
        "observation_source": f"caller_injected_RPT{rpt}_0.1C_CC_CV_model_forward",
        "observation_encoding": {
            "shape": list(ENDPOINT_OBSERVATION_SHAPE),
            "dtype": ENDPOINT_OBSERVATION_DTYPE.name,
            "channels": list(ENDPOINT_OBSERVATION_CHANNELS),
            "points": OBSERVATION_POINTS,
            "network_flattened_dimension": 200,
            "flatten_order": "row-major over (100, 2)",
            "time_reconstructed": False,
            "experimental_noise_added": False,
            "clipping": False,
        },
        "condition_feature_names": list(CONDITION_FEATURE_NAMES),
        "condition_features_exclude_target_theta": True,
        "measured_condition_observation_is_not_training_x": True,
        "solver_success_conditioned_dataset": True,
        "failure_selection_effect": (
            "success-only rows; every attempted candidate and failure is retained by "
            "candidate ID; no retry, refill or candidate replacement"
        ),
        "parameter_truth_available": False,
        "posterior_generated": False,
        "training_started": False,
        "scientific_acceptance": False,
        "fixed_7d_source": "native_endpoint_context.seven_d_log10_values",
        "seven_d_role": seven_d_role,
        "hidden_state_hypothesis": (
            "checkpoint boundary, pending handoff and mechanical LAM are explicit "
            "transfer hypotheses, not reidentified endpoint quantities"
        ),
        "split": {
            "validation_fraction": DEFAULT_VALIDATION_FRACTION,
            "split_seed": int(split_seed),
            "train_count": int(train_ids.size),
            "validation_count": int(validation_ids.size),
            "ready_for_training": 0 < int(train_ids.size) < int(candidate_ids.size),
        },
        "separate_format_reason": (
            "This dataset conditions every row on one fixed native endpoint context and "
            "carries per-row native-condition features. startpoint_training represents the "
            "independent-prior SBI_0.1C dataset, whose manifest status this module does not "
            "reuse; theta/x/dtype/split/candidate-ID conventions are shared, but the "
            "conditioning and candidate source are not interchangeable."
        ),
    }
    return EndpointSbiDataset(
        candidate_ids=candidate_ids,
        sampling_coordinates=sampling_coordinates,
        physical_parameters=physical_parameters,
        parameter_names=parameter_names,
        observations=observations,
        condition_features=condition_features,
        condition_feature_names=CONDITION_FEATURE_NAMES,
        native_condition=native_condition,
        measured_condition_qv=condition.observation_qv,
        train_ids=train_ids,
        validation_ids=validation_ids,
        attempts=tuple(attempts),
        diagnostics=diagnostics_array,
        metadata=metadata,
    )


def _corrected_state_diagnostics(corrected: Any) -> dict[str, Any]:
    diagnostics = {
        "state_kind": getattr(corrected, "state_kind", None),
        "delta_particle_lithium_mol": float(
            getattr(corrected, "delta_particle_lithium_mol")
        ),
    }
    for name in ("inventories_before", "inventories_after"):
        values = getattr(corrected, name, None)
        if isinstance(values, Mapping):
            diagnostics[name] = {
                key: float(value) for key, value in values.items()
            }
    provenance = getattr(corrected, "provenance", None)
    if isinstance(provenance, Mapping):
        diagnostics["mapping_name"] = provenance.get("mapping_name")
        diagnostics["mapping_source"] = provenance.get("source")
        for name in (
            "initialization_semantics",
            "source_model_time_s",
            "source_model_identity",
            "mechanical_lam_increment_mol",
            "mechanical_lam_status",
            "sei_reference_thickness_m",
            "domain_initialisation",
            "accepted_handoff",
            "inventories_after_handoff_before_projection",
            "source_to_handoff_delta",
            "candidate_projection_delta",
        ):
            if name in provenance:
                diagnostics[name] = provenance[name]
    return diagnostics


def _write_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.pending")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def save_endpoint_sbi_dataset(dataset: EndpointSbiDataset, output_root: str | Path) -> Path:
    """Publish the endpoint dataset atomically; an existing root is never overwritten.

    The measured condition Q-V is stored separately from the model training
    observations. No content hash or approval gate is added.
    """
    if not isinstance(dataset, EndpointSbiDataset):
        raise TypeError("dataset must be an EndpointSbiDataset")
    output = validate_output_root(output_root)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}_staging_", dir=output.parent
    ) as staging:
        stage = Path(staging)
        np.savez_compressed(
            stage / "completed_samples.npz",
            candidate_ids=dataset.candidate_ids,
            theta=dataset.sampling_coordinates,
            physical_parameters=dataset.physical_parameters,
            parameter_names=np.asarray(dataset.parameter_names, dtype="U64"),
            observations=dataset.observations,
            condition_features=dataset.condition_features,
            condition_feature_names=np.asarray(
                dataset.condition_feature_names, dtype="U64"
            ),
        )
        np.save(stage / "train_ids.npy", dataset.train_ids)
        np.save(stage / "validation_ids.npy", dataset.validation_ids)
        np.save(stage / "measured_condition_qv.npy", dataset.measured_condition_qv)
        _write_json(stage / "attempts.json", [dict(item) for item in dataset.attempts])
        _write_json(
            stage / "sample_diagnostics.json", [dict(item) for item in dataset.diagnostics]
        )
        _write_json(stage / "native_condition.json", dict(dataset.native_condition))
        _write_json(stage / "manifest.json", dict(dataset.metadata))
        if output.exists():
            raise FileExistsError(f"refusing to overwrite {output}")
        stage.rename(output)
    return output


def load_endpoint_sbi_dataset(root: str | Path) -> EndpointSbiDataset:
    """Load one published endpoint dataset and revalidate its format."""
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != ENDPOINT_SBI_DATASET_STATUS:
        raise ValueError("not an endpoint-conditioned SBI dataset manifest")
    if manifest.get("experiment") != ENDPOINT_SBI_EXPERIMENT:
        raise ValueError("not an endpoint-conditioned SBI experiment")
    with np.load(root / "completed_samples.npz", allow_pickle=False) as data:
        candidate_ids = data["candidate_ids"]
        sampling_coordinates = data["theta"]
        physical_parameters = data["physical_parameters"]
        parameter_names = tuple(str(value) for value in data["parameter_names"])
        observations = data["observations"]
        condition_features = data["condition_features"]
        condition_feature_names = tuple(
            str(value) for value in data["condition_feature_names"]
        )
    train_ids = np.load(root / "train_ids.npy", allow_pickle=False)
    validation_ids = np.load(root / "validation_ids.npy", allow_pickle=False)
    measured_condition_qv = np.load(root / "measured_condition_qv.npy", allow_pickle=False)
    attempts = tuple(json.loads((root / "attempts.json").read_text(encoding="utf-8")))
    diagnostics = tuple(
        json.loads((root / "sample_diagnostics.json").read_text(encoding="utf-8"))
    )
    native_condition = json.loads(
        (root / "native_condition.json").read_text(encoding="utf-8")
    )
    return EndpointSbiDataset(
        candidate_ids=candidate_ids,
        sampling_coordinates=sampling_coordinates,
        physical_parameters=physical_parameters,
        parameter_names=parameter_names,
        observations=observations,
        condition_features=condition_features,
        condition_feature_names=condition_feature_names,
        native_condition=native_condition,
        measured_condition_qv=measured_condition_qv,
        train_ids=train_ids,
        validation_ids=validation_ids,
        attempts=attempts,
        diagnostics=diagnostics,
        metadata=manifest,
    )


def _interval_entry(index: Mapping[str, Any], cell: int, start: int, end: int) -> dict[str, Any]:
    """Return the registered exact cell/start/end interval entry."""
    for entry in index.get("intervals", []):
        if (
            entry.get("cell_id") == cell
            and entry.get("start_rpt_cycle") == start
            and entry.get("end_rpt_cycle") == end
        ):
            return dict(entry)
    raise ValueError(f"interval index has no entry for cell {cell} / RPT{start}->{end}")


def _hidden_inputs(config: Mapping[str, Any], *, data_dir: Path, results_dir: Path) -> dict[str, Any]:
    """Assemble base physical/reservoir/boundary/reference inputs for dataset / replay runs."""
    from dataclasses import asdict

    import pybamm
    from pybamm.input.parameters.lithium_ion.OKane2022 import graphite_volume_change_Ai2020

    from data_processing.mj1_raw_qv import (
        build_custom_rpt_reference_proxy,
        load_rpt_reference_voltages,
    )
    from identification_7d.fixed_parameters import (
        PyBaMMFunctionHypothesis,
        RPT100MechanisticInitialState,
        RPT100ReservoirState,
        load_cell_rpt_11d_draw,
    )
    from cccv_simulation.config import load_p2d_runtime_config
    from cccv_simulation.dryout_bridge import DryoutBoundary
    from cccv_simulation.rpt_protocol import load_nominal_rpt_method_contract
    from cccv_simulation.wetted_domain import SolidLithiumInventory
    from cccv_simulation.wetted_domain_boundary import AccessibleDomainBoundary
    from project_paths import PROJECT_ROOT

    pilot = config.get("interval_pilot", {})
    cell = int(pilot.get("cell_id", 1))
    start = int(pilot.get("start_rpt_cycle", 200))
    lg_root = data_dir / "LG_MJ1"
    draw = load_cell_rpt_11d_draw(
        PROJECT_ROOT,
        cell,
        start,
        summary_path=results_dir / "11D/closed_loop/posterior_summary.npz",
        records_path=lg_root / "observations/records.csv",
    )
    history = str(pilot.get("protocol_history") or Path(draw.source_member).parts[0])
    if "mechanistic_state" in config and "reservoir_state" in config:
        base: Mapping[str, Any] = config
        domain: Mapping[str, Any] = config["wetted_domain"]
        contracts = dict(config.get("source_contracts", {}))
    else:
        _, base, domain, _ = load_p2d_runtime_config(root=PROJECT_ROOT)
        if "fixed_condition_source" in config:
            base = json.loads((PROJECT_ROOT / config["fixed_condition_source"]["base_pilot_config"]).read_text(encoding="utf-8"))
        if "source_contracts" in config and "accessible_domain_contract" in config["source_contracts"]:
            domain = json.loads((PROJECT_ROOT / config["source_contracts"]["accessible_domain_contract"]).read_text(encoding="utf-8"))
        contracts = dict(config.get("source_contracts", {}))

    state = RPT100MechanisticInitialState(
        **base["mechanistic_state"]["values"],
        source_status=base["mechanistic_state"]["source_status"],
        field_provenance=base["mechanistic_state"]["field_provenance"],
    )
    reservoir = RPT100ReservoirState(
        **base["reservoir_state"]["values"],
        source_status=base["reservoir_state"]["source_status"],
        field_provenance=base["reservoir_state"]["field_provenance"],
    )
    seed = domain["accessible_domain_seed"]
    boundary = AccessibleDomainBoundary(
        seed["accessible_fraction"],
        seed["dry_pore_volume_m3"],
        DryoutBoundary.from_seed(asdict(reservoir)),
        SolidLithiumInventory(**seed["dry_solid_increment_mol"]),
    )
    try:
        reference = load_rpt_reference_voltages(cell, history, data_root=data_dir)
    except FileNotFoundError:
        reference = build_custom_rpt_reference_proxy(cell_id=cell, protocol_code=history, data_root=data_dir)
    method_contract = load_nominal_rpt_method_contract(
        PROJECT_ROOT / contracts.get("method_contract", "configs/internal/joule_mj1_rpt_protocol.json")
    )
    solver_config = base.get("solver", config.get("solver", {}))
    function_overrides = {
        "Negative electrode volume change": PyBaMMFunctionHypothesis(
            graphite_volume_change_Ai2020,
            "PyBaMM OKane2022 Ai2020",
            "source_transfer_hypothesis",
            "Existing explicit volume-change transfer hypothesis.",
        )
    }

    def solver_factory():
        return pybamm.IDAKLUSolver(
            rtol=solver_config["rtol"], atol=solver_config["atol"]
        )

    return {
        "draw": draw,
        "state": state,
        "reservoir": reservoir,
        "boundary": boundary,
        "reference": reference,
        "method_contract": method_contract,
        "solver_config": solver_config,
        "solver_factory": solver_factory,
        "function_overrides": function_overrides,
        "plating_state_scale_mol_m3": float(
            base.get("plating_state_scale_mol_m3", base["mechanistic_state"].get("plating_state_scale_mol_m3", 1e-05))
        ),
        "domain": domain,
    }


def _interval_candidate(
    config: Mapping[str, Any],
    hidden: Mapping[str, Any],
    seven_d: Sequence[float] | Mapping[str, float],
    *,
    seven_d_role: str | None = None,
):
    from identification_7d.fixed_parameters import build_joule_mj1_7d_fixed_parameter_candidate

    if seven_d_role is None:
        seven_d_role = str(
            config.get("interval_pilot", {}).get(
                "candidate_role", "interval_posterior_mean"
            )
        )
    return build_joule_mj1_7d_fixed_parameter_candidate(
        eleven_d_draw=hidden["draw"],
        mechanistic_state=hidden["state"],
        reservoir_state=hidden["reservoir"],
        seven_d_log10_values=seven_d,
        seven_d_role=seven_d_role,
        plating_state_scale_mol_m3=hidden["plating_state_scale_mol_m3"],
        function_overrides=hidden["function_overrides"],
    )


def _observed_qv(
    data_dir: Path, *, cell_id: int = 1, rpt_cycle: int = 200
) -> np.ndarray:
    from data_processing.mj1_raw_qv import load_observation_qv

    return load_observation_qv(data_dir, cell_id=int(cell_id), rpt_cycle=int(rpt_cycle))


def _validate_endpoint_checkpoint_metadata(
    path: str | Path, *, expected_cell_id: int = 1, expected_rpt_cycle: int = 200
) -> dict[str, Any]:
    """Check one cell/RPT 0.1C full-charge checkpoint envelope."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"no RPT{expected_rpt_cycle} full-charge checkpoint: {checkpoint_path}")
    payload = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    identity = (payload.get("cell_id"), payload.get("rpt_cycle"))
    if (
        any(isinstance(value, bool) or not isinstance(value, int) for value in identity)
        or identity != (expected_cell_id, expected_rpt_cycle)
    ):
        raise ValueError(
            f"checkpoint must identify cell {expected_cell_id} / RPT{expected_rpt_cycle}"
        )
    batch = payload.get("batch")
    if not isinstance(batch, Mapping):
        raise ValueError("checkpoint must contain its completed RPT batch metadata")
    batch_identity = (batch.get("cell_id"), batch.get("rpt_cycle"))
    if (
        any(isinstance(value, bool) or not isinstance(value, int) for value in batch_identity)
        or batch_identity != (expected_cell_id, expected_rpt_cycle)
    ):
        raise ValueError(
            f"checkpoint batch must identify cell {expected_cell_id} / RPT{expected_rpt_cycle}"
        )
    if batch.get("kind") != "full_charge" or not math.isclose(
        float(batch.get("mode_c_rate", float("nan"))), 0.1, rel_tol=0.0, abs_tol=1e-12
    ):
        raise ValueError(f"checkpoint batch must be the RPT{expected_rpt_cycle} 0.1C full-charge batch")
    provenance = payload.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("checkpoint must retain native source provenance")
    expected_event = f"rpt{expected_rpt_cycle}_full_charge_after_soc_pulses"
    if provenance.get("completed_event") != expected_event:
        raise ValueError(
            f"checkpoint completed event is not the registered cell/RPT endpoint: {expected_event}"
        )
    if provenance.get("source_matched") is not False:
        raise ValueError("checkpoint source_matched status must remain false")
    if provenance.get("full_rpt_protocol_complete") is not False:
        raise ValueError("single full-charge batch must not claim a complete RPT")
    seven_d = payload.get("seven_d_log10_values")
    if not isinstance(seven_d, list) or len(seven_d) != 7:
        raise ValueError("checkpoint must retain all seven fixed interval 7D values")
    try:
        seven_d_tuple = tuple(float(value) for value in seven_d)
    except (TypeError, ValueError) as exc:
        raise ValueError("checkpoint 7D values must be finite log10 coordinates") from exc
    if not all(math.isfinite(value) for value in seven_d_tuple):
        raise ValueError("checkpoint 7D values must be finite log10 coordinates")
    return {
        "path": str(checkpoint_path),
        "cell_id": payload["cell_id"],
        "rpt_cycle": payload["rpt_cycle"],
        "completed_event": provenance["completed_event"],
        "source_matched": provenance["source_matched"],
        "full_rpt_protocol_complete": provenance["full_rpt_protocol_complete"],
        "reference_id": provenance.get("reference_id"),
        "seven_d_log10_values": seven_d_tuple,
    }


def _validate_endpoint_checkpoint_context(
    context: Any, checkpoint_metadata: Mapping[str, Any]
) -> None:
    """Match the loaded native context to its cell/RPT metadata and fixed 7D."""
    expected_identity = (
        checkpoint_metadata["cell_id"], checkpoint_metadata["rpt_cycle"]
    )
    if (context.cell_id, context.rpt_cycle) != expected_identity:
        raise ValueError(
            f"native checkpoint context must identify cell {expected_identity[0]} / RPT{expected_identity[1]}"
        )
    if context.source_phase != checkpoint_metadata["completed_event"]:
        raise ValueError("native checkpoint context has the wrong full-charge endpoint phase")
    if context.soc_zero_anchor_discharge_capacity_ah is not None:
        raise ValueError(
            f"pre-discharge RPT{checkpoint_metadata['rpt_cycle']} checkpoint must not have an SOC zero anchor"
        )
    if tuple(context.seven_d_log10_values) != tuple(
        checkpoint_metadata["seven_d_log10_values"]
    ):
        raise ValueError("native checkpoint context differs from checkpoint-recorded 7D")
