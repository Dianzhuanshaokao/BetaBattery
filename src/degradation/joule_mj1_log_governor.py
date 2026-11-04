"""Bound Joule 7D progress logs and repeated native IC diagnostics.

The 40318 candidate log grew to about 3.7 GB because each ``rpt_progress``
line serialized a cumulative trajectory payload. A later snapshot slims the
payload; this governor is the regression guard. It does not change solver
options, ``calc_ic``, ``init_all_y_ic``, or ``silence_sundials_errors``.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import os
import sys
import threading
from typing import Any, TextIO


PROGRESS_LINE_BYTE_CAP = 4096
NATIVE_IC_MARKER = b"IDAICFailFlag"
NATIVE_IC_MESSAGE = (
    "The linesearch algorithm failed: step too small or too many backtracks."
)


class ProgressLogGovernor:
    """Serialize progress events with a byte cap and identical-line collapse."""

    def __init__(
        self,
        *,
        byte_cap: int = PROGRESS_LINE_BYTE_CAP,
        stream: TextIO | None = None,
    ) -> None:
        if type(byte_cap) is not int or byte_cap < 256:
            raise ValueError("progress byte cap must be an integer of at least 256")
        self.byte_cap = byte_cap
        self.stream = sys.stdout if stream is None else stream
        self.emitted_lines = 0
        self.capped_lines = 0
        self.suppressed_identical_lines = 0
        self._last_line: str | None = None
        self._repeat_count = 0
        self._closed = False

    def emit(self, payload: Mapping[str, Any]) -> str | None:
        """Print one progress line, or return None when it repeats the previous line."""
        if self._closed:
            raise RuntimeError("progress log governor is closed")
        line = json.dumps(payload, allow_nan=False)
        encoded = line.encode("utf-8")
        if len(encoded) > self.byte_cap:
            self.capped_lines += 1
            event = payload.get("event") if isinstance(payload, Mapping) else None
            line = json.dumps(
                {
                    "event": "progress_line_capped",
                    "original_event": event,
                    "original_bytes": len(encoded),
                    "byte_cap": self.byte_cap,
                },
                allow_nan=False,
            )
        if line == self._last_line:
            self._repeat_count += 1
            self.suppressed_identical_lines += 1
            return None
        self._flush_repeat()
        self._last_line = line
        self._repeat_count = 0
        self.emitted_lines += 1
        print(line, file=self.stream, flush=True)
        return line

    def close(self) -> None:
        if self._closed:
            return
        self._flush_repeat()
        self._closed = True

    def _flush_repeat(self) -> None:
        if self._repeat_count <= 0 or self._last_line is None:
            return
        digest = hashlib.sha256(self._last_line.encode("utf-8")).hexdigest()
        summary = json.dumps(
            {
                "event": "progress_identical_lines_suppressed",
                "count": self._repeat_count,
                "line_sha256": digest,
            },
            allow_nan=False,
        )
        print(summary, file=self.stream, flush=True)
        self.emitted_lines += 1
        self._repeat_count = 0


def summarize_native_ic_diagnostic(stderr_text: str) -> dict[str, Any]:
    """Classify one stderr capture without treating it as a solved IC identity.

    The SUNDIALS text cannot separate "too many backtracks" from "step too
    small". Parsing it does not change the solver and does not release training.
    """
    if not isinstance(stderr_text, str):
        raise TypeError("stderr_text must be a string")
    present = (
        "IDAICFailFlag" in stderr_text
        and "idas_ic.c:1410" in stderr_text
        and NATIVE_IC_MESSAGE in stderr_text
    )
    return {
        "native_ic_linesearch_fail_present": present,
        "source_file": "idas_ic.c",
        "source_line": 1410,
        "flag": "IDAICFailFlag",
        "message": NATIVE_IC_MESSAGE,
        "message_distinguishes_backtracks_from_min_step": False,
        "occurrence_count": stderr_text.count("IDAICFailFlag"),
        "scipy_invalid_divide_warning_present": (
            "invalid value encountered in divide" in stderr_text
        ),
        "lab_storage_permission_denied": (
            "Permission denied" in stderr_text and "/data/lab/simulation" in stderr_text
        ),
        "solver_options_changed": False,
        "silence_sundials_errors": False,
        "calc_ic_changed": False,
        "init_all_y_ic_changed": False,
        "call_identity_proven": False,
        "training_eligibility_released": False,
        "parameter_truth_available": False,
        "verdict_emitted": False,
        "scientific_acceptance": False,
    }


class NativeIcStderrThrottle:
    """Forward fd writes, keeping only the first native IC linesearch line.

    SUNDIALS writes the diagnostic with ``os.write``-style fd 2 output, so
    wrapping ``sys.stderr`` is not enough. Non-matching lines pass through.
    """

    def __init__(self, *, fd: int = 2, max_forwarded: int = 1) -> None:
        if type(fd) is not int or fd < 0:
            raise ValueError("fd must be a non-negative integer")
        if type(max_forwarded) is not int or max_forwarded < 1:
            raise ValueError("max_forwarded must be a positive integer")
        self.fd = fd
        self.max_forwarded = max_forwarded
        self.seen = 0
        self.forwarded = 0
        self.suppressed = 0
        self._original: int | None = None
        self._read: int | None = None
        self._thread: threading.Thread | None = None
        self._installed = False

    def __enter__(self) -> "NativeIcStderrThrottle":
        self.install()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    def install(self) -> None:
        if self._installed:
            raise RuntimeError("native IC stderr throttle is already installed")
        self._original = os.dup(self.fd)
        read_fd, write_fd = os.pipe()
        try:
            os.dup2(write_fd, self.fd)
        finally:
            os.close(write_fd)
        self._read = read_fd
        self._thread = threading.Thread(
            target=self._pump, name="joule-mj1-native-ic-stderr", daemon=True,
        )
        self._thread.start()
        self._installed = True

    def close(self) -> None:
        if not self._installed:
            return
        original = self._original
        if original is None:
            raise RuntimeError("native IC stderr throttle lost its saved fd")
        os.dup2(original, self.fd)
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
            if thread.is_alive():
                raise RuntimeError("native IC stderr reader did not stop")
        os.close(original)
        self._original = None
        if self._read is not None:
            os.close(self._read)
            self._read = None
        self._thread = None
        self._installed = False
        if self.suppressed:
            summary = (
                "[joule_mj1_log_governor] suppressed "
                f"{self.suppressed} repeated native IC linesearch lines\n"
            ).encode()
            os.write(self.fd, summary)

    def _pump(self) -> None:
        assert self._read is not None and self._original is not None
        buffer = b""
        while True:
            try:
                chunk = os.read(self._read, 4096)
            except OSError:
                break
            if not chunk:
                break
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                self._handle(line + b"\n")
        if buffer:
            self._handle(buffer)

    def _handle(self, line: bytes) -> None:
        assert self._original is not None
        if NATIVE_IC_MARKER in line:
            self.seen += 1
            if self.forwarded < self.max_forwarded:
                self.forwarded += 1
                os.write(self._original, line)
            else:
                self.suppressed += 1
            return
        os.write(self._original, line)
