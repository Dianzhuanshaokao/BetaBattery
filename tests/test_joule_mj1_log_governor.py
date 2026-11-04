"""Log cap, identical-line collapse, and native IC stderr throttle."""

import io
import os
from pathlib import Path

from degradation.joule_mj1_log_governor import (
    PROGRESS_LINE_BYTE_CAP,
    NativeIcStderrThrottle,
    ProgressLogGovernor,
    summarize_native_ic_diagnostic,
)
from scripts.joule_mj1_7d_log_governor_smoke import run_smoke


# Quoted from the diagnostic bundle logs/mj1_7d_candidate5-40318.err (465 bytes).
STDERR_40318 = (
    "WARNING: lab storage unavailable; using project results fallback: "
    "[Errno 13] Permission denied: '/data/lab/simulation'\n"
    "/home/zxsun/miniconda3/envs/pp/lib/python3.11/site-packages/scipy/interpolate/"
    "_interpolate.py:501: RuntimeWarning: invalid value encountered in divide\n"
    "  slope = (y_hi - y_lo) / (x_hi - x_lo)[:, None]\n"
    "[ERROR][rank 0][/project/sundials/src/idas/idas_ic.c:1410][IDAICFailFlag] "
    "The linesearch algorithm failed: step too small or too many backtracks.\n"
)


def test_progress_governor_caps_and_collapses_identical_lines():
    stream = io.StringIO()
    governor = ProgressLogGovernor(stream=stream)
    huge = governor.emit({"event": "rpt_progress", "blob": "x" * 10000})
    first = governor.emit({"event": "tick", "n": 1})
    repeated = governor.emit({"event": "tick", "n": 1})
    governor.close()
    text = stream.getvalue()

    assert huge is not None and "progress_line_capped" in huge
    assert "xxxx" not in text
    assert len(huge.encode("utf-8")) <= PROGRESS_LINE_BYTE_CAP
    assert first is not None
    assert repeated is None
    assert governor.capped_lines == 1
    assert governor.suppressed_identical_lines == 1
    assert "progress_identical_lines_suppressed" in text


def test_distinct_small_events_are_not_suppressed():
    stream = io.StringIO()
    governor = ProgressLogGovernor(stream=stream)
    governor.emit({"event": "solver_step_started", "step_index": 0})
    governor.emit({"event": "solver_step_started", "step_index": 1})
    governor.close()

    assert governor.suppressed_identical_lines == 0
    assert governor.capped_lines == 0
    assert stream.getvalue().count("solver_step_started") == 2


def test_40318_stderr_is_one_unresolved_linesearch_failure():
    summary = summarize_native_ic_diagnostic(STDERR_40318)

    assert len(STDERR_40318.encode()) == 465
    assert summary["native_ic_linesearch_fail_present"] is True
    assert summary["occurrence_count"] == 1
    assert summary["source_line"] == 1410
    assert summary["message_distinguishes_backtracks_from_min_step"] is False
    assert summary["scipy_invalid_divide_warning_present"] is True
    assert summary["lab_storage_permission_denied"] is True
    assert summary["solver_options_changed"] is False
    assert summary["silence_sundials_errors"] is False
    assert summary["calc_ic_changed"] is False
    assert summary["init_all_y_ic_changed"] is False
    assert summary["call_identity_proven"] is False
    assert summary["training_eligibility_released"] is False
    assert summary["parameter_truth_available"] is False
    assert summary["verdict_emitted"] is False


def test_native_ic_fd_throttle_forwards_the_first_line_only():
    out_read, out_write = os.pipe()
    target = os.dup(out_write)
    os.close(out_write)
    line = (
        b"[ERROR][rank 0][/project/sundials/src/idas/idas_ic.c:1410][IDAICFailFlag] "
        b"The linesearch algorithm failed: step too small or too many backtracks.\n"
    )
    try:
        with NativeIcStderrThrottle(fd=target, max_forwarded=1) as throttle:
            os.write(target, line)
            os.write(target, line)
            os.write(target, b"kept-unrelated\n")
        assert throttle.seen == 2
        assert throttle.forwarded == 1
        assert throttle.suppressed == 1
    finally:
        os.close(target)
    captured = b""
    while True:
        chunk = os.read(out_read, 65536)
        if not chunk:
            break
        captured += chunk
    os.close(out_read)

    assert captured.count(b"IDAICFailFlag") == 1
    assert b"kept-unrelated" in captured
    assert b"suppressed 1 repeated native IC linesearch lines" in captured


def test_log_governor_smoke_writes_a_report_without_claiming_a_solve(tmp_path):
    report = run_smoke(tmp_path / "smoke")

    assert report["dfn_executed"] is False
    assert report["capped_lines"] == 1
    assert report["native_ic_suppressed"] == 1
    assert report["scientific_acceptance"] is False
    assert Path(tmp_path / "smoke" / "log_governor_smoke.json").is_file()
