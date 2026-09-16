import subprocess
from pathlib import Path

import pytest

import scripts.submit_eol_matrix as submit_eol_matrix

from degradation.eol_slurm import (
    MatrixChunk,
    build_sbatch_commands,
    parse_max_array_size,
    select_two_nodes,
    split_matrix_chunks,
)


SINFO = """\
c4|idle|0/64/0/64
c5|mix|10/54/0/64
c6|down|0/0/64/64
c7|idle|0/32/0/32
c9|idle|0/48/0/48
c12|idle|0/96/0/96
"""


def test_select_two_nodes_uses_only_healthy_allowlisted_nodes_with_most_free_cpus():
    nodes = select_two_nodes(SINFO, ["c4", "c5", "c6", "c7", "c9"])

    assert [node.name for node in nodes] == ["c4", "c5"]
    assert [node.idle_cpus for node in nodes] == [64, 54]
    assert sum(node.total_cpus for node in nodes) == 128


def test_select_two_nodes_refuses_when_fewer_than_two_are_queryable():
    with pytest.raises(RuntimeError, match="two healthy"):
        select_two_nodes("c4|idle|0/64/0/64\n", ["c4", "c5"])


def test_parse_max_array_size_and_split_use_local_zero_based_indices():
    assert parse_max_array_size("MaxArraySize = 1001\nSchedulerType = sched/backfill\n") == 1001
    chunks = split_matrix_chunks(6000, 1001)

    assert chunks == [
        MatrixChunk(0, 1001),
        MatrixChunk(1001, 1001),
        MatrixChunk(2002, 1001),
        MatrixChunk(3003, 1001),
        MatrixChunk(4004, 1001),
        MatrixChunk(5005, 995),
    ]
    mapped = [chunk.global_start + local for chunk in chunks for local in range(chunk.size)]
    assert mapped == list(range(6000))
    assert all(chunk.size <= 1001 for chunk in chunks)


def test_sbatch_commands_alternate_single_nodes_and_offset_every_chunk():
    nodes = select_two_nodes(SINFO, ["c4", "c5", "c6", "c7", "c9"])
    chunks = [MatrixChunk(0, 1001), MatrixChunk(1001, 999)]

    commands = build_sbatch_commands(
        chunks,
        nodes,
        sbatch_script="slurm/run_eol_trajectory_array.sbatch",
        exports={
            "CONFIG_PATH": "configs/gate.json",
            "INVENTORY_PATH": "/data/primary.jsonl",
            "REPLACEMENTS_PATH": "/data/replacements.jsonl",
            "STORAGE_ROOT": "/data/run",
        },
    )

    assert len(commands) == 2
    assert "--nodelist=c4" in commands[0]
    assert "--nodelist=c5" in commands[1]
    assert "--array=0-1000%64" in commands[0]
    assert "--array=0-998%64" in commands[1]
    assert any("MATRIX_OFFSET=0" in argument for argument in commands[0])
    assert any("MATRIX_OFFSET=1001" in argument for argument in commands[1])
    assert all("--cpus-per-task" not in " ".join(command) for command in commands)


def test_query_surfaces_slurm_stderr(monkeypatch):
    def fail(*_args, **_kwargs):
        raise subprocess.CalledProcessError(
            returncode=1,
            cmd=["sbatch"],
            stderr="sbatch: error: invalid number of nodes (-N 2-1)\n",
        )

    monkeypatch.setattr(submit_eol_matrix.subprocess, "run", fail)

    with pytest.raises(RuntimeError, match="invalid number of nodes"):
        submit_eol_matrix._query(["sbatch"])


def test_array_wrapper_uses_the_pp_environment_interpreter_explicitly():
    wrapper = (
        Path(__file__).resolve().parents[1] / "slurm" / "run_eol_trajectory_array.sbatch"
    ).read_text(encoding="utf-8")

    assert (
        "/home/zxsun/miniconda3/envs/pp/bin/python "
        "scripts/run_eol_trajectory_task.py"
    ) in wrapper
