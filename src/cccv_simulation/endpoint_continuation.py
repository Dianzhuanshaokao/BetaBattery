"""Build endpoint candidates for the CCCV RPT tail and interval."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import math
from typing import Any


SEVEN_D_DIMENSION = 7


@dataclass(frozen=True)
class ContinuationTarget:
    """One corrected endpoint target ready for the RPT tail and CCCV engine.

    ``request`` is the complete 11D endpoint mapping request, ``forward`` is
    the corrected same-domain P2D forward, and the two kwargs mappings carry
    the explicit RPT-tail and engine assembly inputs. A sequential 7D update
    can preserve the checkpoint vector through the direct RPT reload gate and
    apply the interval posterior only to the CCCV engine candidate.
    """

    request: Any
    forward: Any
    accessible_fraction: float
    reference: Mapping[str, Any]
    rpt_run_kwargs: Mapping[str, Any]
    engine_kwargs: Mapping[str, Any]
    candidate: Any = None
    rpt_tail_seven_d_log10_values: tuple[float, ...] | None = None
    rpt_tail_seven_d_role: str | None = None


def _finite_seven_d(values: Sequence[float]) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError("seven_d_log10_values must contain seven finite log10 values")
    try:
        seven_d = tuple(float(value) for value in values)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "seven_d_log10_values must contain seven finite log10 values"
        ) from exc
    if len(seven_d) != SEVEN_D_DIMENSION or not all(math.isfinite(v) for v in seven_d):
        raise ValueError("seven_d_log10_values must contain seven finite log10 values")
    return seven_d


def _default_candidate_builder(**kwargs: Any) -> Any:
    from identification_7d.fixed_parameters import (
        build_endpoint_fixed_parameter_candidate,
    )

    return build_endpoint_fixed_parameter_candidate(**kwargs)


def prepare_endpoint_targets(
    *,
    request: Any,
    source_parameter_values: Any,
    seven_d_log10_values: Sequence[float],
    seven_d_role: str,
    sei_reference_thickness_m: float,
    accessible_fraction: float,
    reference: Mapping[str, Any],
    rpt_run_kwargs: Mapping[str, Any],
    engine_kwargs: Mapping[str, Any],
    forward_factory: Callable[[Any, tuple[float, ...]], Any],
    rpt_tail_seven_d_log10_values: Sequence[float] | None = None,
    rpt_tail_seven_d_role: str | None = None,
    candidate_builder: Callable[..., Any] | None = None,
    equation_diagnostic: Any | None = None,
) -> ContinuationTarget:
    """Build the fixed 11D/7D endpoint candidate and its corrected forward.

    The engine prepares the corrected endpoint after assembly. This function replaces the 11D/7D keys on the caller's source parameter
    set, builds the target forward once from those parameters, and injects the
    candidate into the RPT-tail and engine assembly inputs. It does not solve,
    retry, or normalize anything.
    """
    seven_d = _finite_seven_d(seven_d_log10_values)
    builder = candidate_builder or _default_candidate_builder
    candidate = builder(
        source_parameter_values=source_parameter_values,
        sampling_parameter_names=tuple(request.sampling_parameter_names),
        physical_parameters_by_name=dict(request.physical_parameters_by_name),
        seven_d_log10_values=seven_d,
        seven_d_role=str(seven_d_role),
        sei_reference_thickness_m=float(sei_reference_thickness_m),
    )
    if candidate is None:
        raise ValueError("endpoint candidate builder returned no candidate")
    if rpt_tail_seven_d_log10_values is None:
        rpt_tail_seven_d = seven_d
        rpt_tail_role = str(seven_d_role)
        rpt_candidate = candidate
    else:
        if not isinstance(rpt_tail_seven_d_role, str) or not rpt_tail_seven_d_role.strip():
            raise ValueError("rpt_tail_seven_d_role is required with a separate RPT-tail vector")
        rpt_tail_seven_d = _finite_seven_d(rpt_tail_seven_d_log10_values)
        rpt_tail_role = rpt_tail_seven_d_role
        rpt_candidate = builder(
            source_parameter_values=source_parameter_values,
            sampling_parameter_names=tuple(request.sampling_parameter_names),
            physical_parameters_by_name=dict(request.physical_parameters_by_name),
            seven_d_log10_values=rpt_tail_seven_d,
            seven_d_role=rpt_tail_role,
            sei_reference_thickness_m=float(sei_reference_thickness_m),
        )
        if rpt_candidate is None:
            raise ValueError("RPT-tail candidate builder returned no candidate")
    forward = forward_factory(
        rpt_candidate.parameter_values,
        rpt_tail_seven_d,
        **(
            {"equation_diagnostic": equation_diagnostic}
            if equation_diagnostic is not None
            else {}
        ),
    )
    tail_kwargs = dict(rpt_run_kwargs)
    tail_kwargs["full_parameter_values"] = rpt_candidate.parameter_values
    tail_kwargs["log10_7d_parameters"] = rpt_tail_seven_d
    tail_kwargs["_endpoint_rpt_tail_seven_d_role"] = rpt_tail_role
    engine = dict(engine_kwargs)
    engine["candidate"] = candidate
    if equation_diagnostic is not None:
        tail_kwargs["equation_diagnostic"] = equation_diagnostic
        engine["equation_diagnostic"] = equation_diagnostic
        engine["_target_candidate_forward_factory"] = (
            lambda equation_diagnostic=equation_diagnostic: forward_factory(
                candidate.parameter_values,
                seven_d,
                equation_diagnostic=equation_diagnostic,
            )
        )
    elif rpt_tail_seven_d_log10_values is not None:
        engine["_target_candidate_forward_factory"] = lambda: forward_factory(
            candidate.parameter_values, seven_d
        )
    return ContinuationTarget(
        request=request,
        forward=forward,
        accessible_fraction=float(accessible_fraction),
        reference=dict(reference),
        rpt_run_kwargs=tail_kwargs,
        engine_kwargs=engine,
        candidate=candidate,
        rpt_tail_seven_d_log10_values=rpt_tail_seven_d,
        rpt_tail_seven_d_role=rpt_tail_role,
    )
