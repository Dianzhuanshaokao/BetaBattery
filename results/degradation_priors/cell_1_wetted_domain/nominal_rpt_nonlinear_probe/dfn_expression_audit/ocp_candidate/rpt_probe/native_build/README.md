# Isolated native observer builds

## 39283 historical output

39283 failed during SUNDIALS LAPACK discovery. SuiteSparse configured, built
and installed; SUNDIALS/extension compilation and import were not reached.
The budget is closed. See [terminal audit](terminal_audit.json).

The existing `source/`, `build/`, `prefix/`, `python/` and `logs/` belong to
39283 and are retained in place. There is no successful `build_manifest.json`.
These outputs are not inputs to a retry or a qualified native environment.

## Subsequent independently approved builds

The Slurm entry takes CONFIG and OUTPUT_ROOT and writes to
`OUTPUT_ROOT/<SLURM_JOB_ID>/`, with fresh source/build/prefix/python trees.
Use this directory as OUTPUT_ROOT. Existing outputs are never overwritten.
Each run creates its own README and, only on success, a build manifest with
commands and source/tool/binary/dependency hashes.

A build authorizes one import/version/property check, no DFN, IDASolve/IC or
training. Nothing is installed into the original `pp` environment.

## 39289 independent build

[39289 audit](39289/terminal_audit.json): all three build stages linked, but
the only import/property check failed; budget closed. LAPACK real linking
succeeded. The extension remains unqualified for use; no solver was called.

## 39295 independent import diagnostic

[39295 audit](39295/terminal_audit.json): dependencies resolved, then the only
import failed with SIGSEGV (-11) before version/property checks. Budget closed;
no build or solver call. The exact native frame is still missing.

## 39299 independent GDB attempt

[39299 audit](39299/terminal_audit.json): GDB8.2 rejected a whitespace-bearing
`-c` argument before starting the inferior. Budget closed;0import/stack/solver.
The script-file argv correction is mock-tested, not executed.

## 39301 completed bounded stack collection

[39301 audit](39301/terminal_audit.json): one inferior/import SIGSEGV,
PC0 with std::string/extension initialization frames and actual mappings.
The diagnostic completed and budget closed;extension import remains failed.
No build or solver ran.
