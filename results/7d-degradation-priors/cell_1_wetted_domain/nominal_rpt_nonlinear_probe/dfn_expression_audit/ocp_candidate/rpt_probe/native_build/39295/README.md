# IDAKLU Import Diagnostic

Read-only verification of the SHA-bound 39289 extension and one import/property check. No build or solver call is performed.

## 39295 terminal result

FAILED/2:0 after2s; run allowance used up. The dependency check succeeded with no
missing libraries. The one import subprocess returned -11 (SIGSEGV).
Only `before_import` was printed; faulthandler stops in the bound package
`__init__.py:7` at extension execution. No version/source/property assertion
was reached. The exact C/C++ cause remains unresolved.

See [terminal check](terminal_audit.json), [diagnostic report](import_diagnostic.json),
[import log](import.log) and [dependency log](ldd.log). No configuration,
compilation, installation, DFN, IDASolve/IC or training ran. No repeat import
was made. The original39289 binary and historical failure records are unchanged.
