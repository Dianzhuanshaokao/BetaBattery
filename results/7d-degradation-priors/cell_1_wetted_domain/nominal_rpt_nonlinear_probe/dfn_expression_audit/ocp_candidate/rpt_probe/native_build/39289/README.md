# Isolated native observer build

Pinned source archives and the approved observer patch are in `source/`;
CMake build trees are in `build/`; private SuiteSparse/SUNDIALS libraries are
in `prefix/`; the copied Python package and extension are in `python/`.
`build_manifest.json` records commands and source/tool/binary/dependency hashes.
The run performs one import/property check only; it does not call a solver or
construct a DFN. Nothing is installed into the active `pp` environment.

## 39289 terminal status

FAILED/2:0 after 19m25s; run allowance used up, no retry. All three configure/build
stages completed, with SuiteSparse and SUNDIALS installed privately.
The only import/property check returned nonzero with an empty log; its
subprocess returncode was not preserved by the executed driver.
No successful build_manifest.json exists. See [terminal check](terminal_audit.json).

The linked extension is not accepted for use. No DFN, IDASolve/IC or training
ran. Source/build/private prefix/extension/logs are retained for diagnosis;
the original pp environment and older outputs are unchanged.
