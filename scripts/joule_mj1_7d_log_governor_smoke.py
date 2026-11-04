"""Exercise the progress cap and native-IC throttle without a DFN solve."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import select
import sys

from degradation.joule_mj1_log_governor import (
    NATIVE_IC_MESSAGE,
    ProgressLogGovernor,
    summarize_native_ic_diagnostic,
    NativeIcStderrThrottle,
)


def run_smoke(output_dir: Path) -> dict:
    """Write a small report. This function does not import PyBaMM."""
    output_dir.mkdir(parents=True, exist_ok=False)
    stream = io.StringIO()
    governor = ProgressLogGovernor(stream=stream)
    governor.emit({"event": "rpt_progress", "blob": "x" * 10000})
    governor.emit({"event": "tick", "n": 1})
    governor.emit({"event": "tick", "n": 1})
    governor.close()
    text = stream.getvalue()

    out_read, out_write = os.pipe()
    target = os.dup(out_write)
    os.close(out_write)
    line = (
        "[ERROR][rank 0][/project/sundials/src/idas/idas_ic.c:1410][IDAICFailFlag] "
        + NATIVE_IC_MESSAGE
        + "\n"
    ).encode()
    try:
        with NativeIcStderrThrottle(fd=target, max_forwarded=1) as throttle:
            os.write(target, line)
            os.write(target, line)
            os.write(target, b"kept-unrelated\n")
        seen, forwarded, suppressed = throttle.seen, throttle.forwarded, throttle.suppressed
    finally:
        os.close(target)
    captured = b""
    while True:
        ready, _, _ = select.select([out_read], [], [], 2.0)
        if not ready:
            break
        chunk = os.read(out_read, 65536)
        if not chunk:
            break
        captured += chunk
    os.close(out_read)

    report = {
        "purpose": "joule_mj1_7d_log_governor_smoke",
        "dfn_executed": False,
        "capped_lines": governor.capped_lines,
        "suppressed_identical_lines": governor.suppressed_identical_lines,
        "progress_text": text,
        "native_ic_seen": seen,
        "native_ic_forwarded": forwarded,
        "native_ic_suppressed": suppressed,
        "native_ic_capture_count": captured.count(b"IDAICFailFlag"),
        "unrelated_line_kept": b"kept-unrelated" in captured,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "scientific_acceptance": False,
    }
    path = output_dir / "log_governor_smoke.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    report = run_smoke(args.output_dir)
    diagnostic = summarize_native_ic_diagnostic("")
    if report["capped_lines"] != 1 or report["suppressed_identical_lines"] != 1:
        print("ERROR: log governor smoke did not cap or collapse", file=sys.stderr)
        return 1
    if report["native_ic_capture_count"] != 1 or report["native_ic_suppressed"] != 1:
        print("ERROR: native IC throttle smoke did not keep a single line", file=sys.stderr)
        return 1
    if diagnostic["solver_options_changed"] is not False:
        print("ERROR: diagnostic summary changed solver options", file=sys.stderr)
        return 1
    print(json.dumps({
        "event": "log_governor_smoke_complete",
        "output": str(args.output_dir / "log_governor_smoke.json"),
        "dfn_executed": False,
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
