"""Pure parsing and rendering helpers for the Gate 2B Slurm matrix."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Mapping, Sequence


@dataclass(frozen=True)
class NodeCapacity:
    name: str
    state: str
    allocated_cpus: int
    idle_cpus: int
    other_cpus: int
    total_cpus: int


@dataclass(frozen=True)
class MatrixChunk:
    global_start: int
    size: int


def select_two_nodes(sinfo_text: str, allowed_nodes: Sequence[str]) -> list[NodeCapacity]:
    allowed = set(allowed_nodes)
    healthy_states = {"idle", "mix", "allocated", "alloc"}
    nodes: list[NodeCapacity] = []
    for raw_line in sinfo_text.splitlines():
        parts = raw_line.strip().split("|")
        if len(parts) != 3 or parts[0] not in allowed:
            continue
        state = parts[1].lower().rstrip("*~+#")
        try:
            allocated, idle, other, total = (int(value) for value in parts[2].split("/"))
        except ValueError:
            continue
        if state not in healthy_states or idle <= 0:
            continue
        nodes.append(NodeCapacity(parts[0], state, allocated, idle, other, total))
    nodes.sort(key=lambda node: (-node.idle_cpus, -node.total_cpus, node.name))
    if len(nodes) < 2:
        raise RuntimeError("Gate 2B requires two healthy queryable allowed CPU nodes")
    return nodes[:2]


def parse_max_array_size(scontrol_text: str) -> int:
    match = re.search(r"\bMaxArraySize\s*=\s*(\d+)", scontrol_text)
    if match is None:
        raise ValueError("Slurm configuration does not report MaxArraySize")
    value = int(match.group(1))
    if value < 1:
        raise ValueError("MaxArraySize must be positive")
    return value


def split_matrix_chunks(total: int, max_array_size: int) -> list[MatrixChunk]:
    if total < 1 or max_array_size < 1:
        raise ValueError("Matrix size and MaxArraySize must be positive")
    return [
        MatrixChunk(global_start=start, size=min(max_array_size, total - start))
        for start in range(0, int(total), int(max_array_size))
    ]


def build_sbatch_commands(
    chunks: Sequence[MatrixChunk],
    nodes: Sequence[NodeCapacity],
    *,
    sbatch_script: str,
    exports: Mapping[str, str],
) -> list[list[str]]:
    if len(nodes) != 2:
        raise ValueError("Gate 2B submission requires exactly two selected nodes")
    commands: list[list[str]] = []
    for chunk_index, chunk in enumerate(chunks):
        node = nodes[chunk_index % len(nodes)]
        exported = {**exports, "MATRIX_OFFSET": str(chunk.global_start)}
        export_argument = "--export=ALL," + ",".join(
            f"{key}={value}" for key, value in sorted(exported.items())
        )
        commands.append(
            [
                "sbatch",
                "--parsable",
                f"--nodelist={node.name}",
                f"--array=0-{chunk.size - 1}%{node.total_cpus}",
                export_argument,
                sbatch_script,
            ]
        )
    return commands
