"""Plan new Li2025 7D prior draws without reopening closed candidate ids.

Closed jobs 40196, 40305, 40318, 40341, and 40511 stay closed. New draws use
candidate ids at or above 8, one attempt, and no native-state continuation.
Planning does not import PyBaMM. Execution stays behind the contract gate.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from degradation.li2025_7d_parameters import sample_li2025_7d_log10


CLOSED_CANDIDATE_ID_MAX = 7
DEFAULT_CANDIDATE_ID_START = 8


def assert_campaign_execution_authorized(contract: Mapping[str, Any]) -> None:
    """Refuse numerical execution until a named authorization is present."""
    if contract.get("execution_approved") is not True:
        raise PermissionError(
            "campaign execution_approved is false; no model, solver, or DFN input was accessed"
        )
    authorization = contract.get("authorization")
    if not isinstance(authorization, str) or not authorization.strip():
        raise PermissionError("campaign execution requires a non-empty named authorization")


def campaign_candidate_ids(contract: Mapping[str, Any], scope: str) -> list[int]:
    """Return the pilot or formal id block. Ids 0–7 are rejected."""
    if scope not in {"pilot", "formal"}:
        raise ValueError("campaign scope must be pilot or formal")
    start = contract.get("candidate_id_start", DEFAULT_CANDIDATE_ID_START)
    count_key = "pilot_candidate_count" if scope == "pilot" else "formal_candidate_count"
    count = contract.get(count_key)
    if isinstance(start, bool) or not isinstance(start, int) or start < DEFAULT_CANDIDATE_ID_START:
        raise ValueError("candidate_id_start must be an integer greater than or equal to 8")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError(f"{count_key} must be a positive integer")
    identifications = list(range(start, start + count))
    closed = set(contract.get("closed_candidate_ids", range(CLOSED_CANDIDATE_ID_MAX + 1)))
    if set(identifications) & set(closed):
        raise ValueError("campaign ids overlap the closed 0–7 candidate budget")
    return identifications


def plan_prior_draws(
    *,
    campaign_seed: int,
    candidate_ids: Sequence[int],
    generator_fingerprint: str,
) -> list[dict[str, Any]]:
    """Draw one independent log10 vector per candidate id.

    The generator is ``SeedSequence([campaign_seed, candidate_id])``. Repeating
    the call repeats the coordinates. This is not a simulated voltage.
    """
    if isinstance(campaign_seed, bool) or not isinstance(campaign_seed, int) or campaign_seed < 0:
        raise ValueError("campaign_seed must be a non-negative integer")
    if not isinstance(generator_fingerprint, str) or not generator_fingerprint.strip():
        raise ValueError("generator_fingerprint must name one generator")
    if generator_fingerprint == "40196_legacy_voltage_format_g":
        raise ValueError("the legacy 40196 voltage-format generator cannot seed a new campaign")
    if isinstance(candidate_ids, (str, bytes)) or not candidate_ids:
        raise ValueError("candidate_ids must be a non-empty sequence")
    draws = []
    seen: set[int] = set()
    for candidate_id in candidate_ids:
        if isinstance(candidate_id, bool) or not isinstance(candidate_id, int):
            raise ValueError("candidate ids must be integers")
        if candidate_id <= CLOSED_CANDIDATE_ID_MAX:
            raise ValueError("candidate ids 0–7 belong to the closed budget")
        if candidate_id in seen:
            raise ValueError("candidate ids must be unique")
        seen.add(candidate_id)
        rng = np.random.default_rng(np.random.SeedSequence([campaign_seed, candidate_id]))
        theta = sample_li2025_7d_log10(rng, 1)[0]
        draws.append({
            "candidate_id": candidate_id,
            "seven_d_log10": [float(value) for value in theta],
            "seed_sequence": [campaign_seed, candidate_id],
            "generator_fingerprint": generator_fingerprint,
            "attempt_policy": "one_attempt_no_refill",
            "continues_native_state": False,
            "parameter_truth_available": False,
            "verdict_emitted": False,
            "source_matched": False,
            "dataset_identity": "joule_adapted",
        })
    return draws


def plan_campaign(contract: Mapping[str, Any], scope: str) -> dict[str, Any]:
    """Return the draw plan. This function does not authorize execution."""
    identifications = campaign_candidate_ids(contract, scope)
    draws = plan_prior_draws(
        campaign_seed=int(contract["campaign_seed"]),
        candidate_ids=identifications,
        generator_fingerprint=str(contract["generator_fingerprint"]),
    )
    return {
        "purpose": "joule_mj1_7d_candidate_campaign_plan",
        "scope": scope,
        "execution_approved": contract.get("execution_approved") is True,
        "candidate_ids": identifications,
        "draws": draws,
        "generator_fingerprint": contract["generator_fingerprint"],
        "excluded_generator_fingerprints": list(
            contract.get("excluded_generator_fingerprints", ["40196_legacy_voltage_format_g"])
        ),
        "continues_closed_budget_state": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "scientific_acceptance": False,
        "dataset_identity": "joule_adapted",
        "source_matched": False,
    }


def execute_campaign_candidate(
    contract: Mapping[str, Any],
    candidate_id: int,
    *,
    runner: Callable[[Mapping[str, Any]], Any],
    scope: str = "formal",
) -> Any:
    """Authorize first, then hand one planned draw to the caller-supplied runner."""
    assert_campaign_execution_authorized(contract)
    if scope not in {"pilot", "formal"}:
        raise ValueError("campaign scope must be pilot or formal")
    allowed = set(campaign_candidate_ids(contract, "pilot"))
    allowed.update(campaign_candidate_ids(contract, "formal"))
    if candidate_id not in allowed:
        raise ValueError(f"candidate {candidate_id} is outside the campaign id block")
    draws = plan_prior_draws(
        campaign_seed=int(contract["campaign_seed"]),
        candidate_ids=[candidate_id],
        generator_fingerprint=str(contract["generator_fingerprint"]),
    )
    return runner(draws[0])
