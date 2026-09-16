import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from degradation.eol_inventory import (
    build_inventory_bundle,
    build_primary_inventory,
    build_replacement_inventory,
    load_inventory_row,
    write_inventory_jsonl,
)


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "route_a_gate2b_eol_6000.json"


def _config():
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def test_inventory_has_balanced_unique_primary_and_replacement_rows():
    config = _config()
    primary = build_primary_inventory(config)
    replacement = build_replacement_inventory(config)
    rows = primary + replacement

    assert len(primary) == 6000
    assert len(replacement) == 1200
    assert Counter((row.ambient_temperature_k, row.protocol_family) for row in primary) == {
        (283.15, "cccv"): 1000,
        (283.15, "mscccv"): 1000,
        (298.15, "cccv"): 1000,
        (298.15, "mscccv"): 1000,
        (313.15, "cccv"): 1000,
        (313.15, "mscccv"): 1000,
    }
    assert set(Counter((row.ambient_temperature_k, row.protocol_family) for row in replacement).values()) == {200}
    assert len({row.trajectory_id for row in rows}) == 7200
    assert len({row.matrix_index for row in rows}) == 7200
    assert len({row.simulation_attempt_id for row in rows}) == 7200
    assert [row.trajectory_id for row in primary] == list(range(6000))


def test_inventory_actions_obey_protocol_bounds_and_sampler_labels():
    config = _config()
    primary = build_primary_inventory(config)
    replacement = build_replacement_inventory(config)

    for row in primary + replacement:
        action = np.asarray(row.action.to_array())
        if row.protocol_family == "cccv":
            assert np.all(action == action[0])
            assert 0.5 <= action[0] <= 1.5
        else:
            assert np.all(action >= [0.5, 0.5, 0.5, 0.4])
            assert np.all(action <= [3.0, 2.5, 2.0, 1.5])

    assert {row.sampler for row in primary} == {"latin_hypercube"}
    assert {row.sampler for row in replacement} == {"sobol_replacement"}


def test_inventory_is_deterministic_and_reserve_actions_do_not_duplicate_primary():
    config = _config()
    first_primary = build_primary_inventory(config)
    second_primary = build_primary_inventory(config)
    first_replacement = build_replacement_inventory(config)
    second_replacement = build_replacement_inventory(config)

    assert [row.to_json() for row in first_primary] == [row.to_json() for row in second_primary]
    assert [row.to_json() for row in first_replacement] == [row.to_json() for row in second_replacement]

    for temperature_k in config["ambient_temperatures_k"]:
        for protocol_family in config["protocol_families"]:
            primary_actions = {
                tuple(np.round(row.action.to_array(), 12))
                for row in first_primary
                if row.ambient_temperature_k == temperature_k and row.protocol_family == protocol_family
            }
            replacement_actions = {
                tuple(np.round(row.action.to_array(), 12))
                for row in first_replacement
                if row.ambient_temperature_k == temperature_k and row.protocol_family == protocol_family
            }
            assert primary_actions.isdisjoint(replacement_actions)


def test_jsonl_round_trip_loads_primary_row_by_matrix_index(tmp_path):
    rows = build_primary_inventory(_config())[:3]
    output = tmp_path / "primary.jsonl"

    write_inventory_jsonl(rows, output)

    assert load_inventory_row(output, 1) == rows[1]


def test_inventory_bundle_refuses_hash_drift_without_new_run_id(tmp_path):
    config = _config()
    first = build_inventory_bundle(config, tmp_path / "inventory")
    repeated = build_inventory_bundle(config, tmp_path / "inventory")
    assert first == repeated
    assert Path(first["primary_path"]).exists()
    assert Path(first["replacement_path"]).exists()

    changed = dict(config)
    changed["seed"] = config["seed"] + 1
    with pytest.raises(ValueError, match="hash differs"):
        build_inventory_bundle(changed, tmp_path / "inventory")

    alternate = build_inventory_bundle(changed, tmp_path / "inventory", new_run_id="seed-2")
    assert Path(alternate["manifest_path"]).parent.name == "seed-2"
