# IDAKLU Native Backtrace

One SHA-bound GDB import run. A captured native stack is diagnostic evidence, not an extension acceptance or physical result.

## 39301 terminal result

The diagnostic completed (Slurm COMPLETED/0:0, GDB return0) in7s.
The only inferior/import failed with SIGSEGV before after_import.
The PC was0; the stack contains std::string construction, extension frames
and PyModule_ExecDef. A bounded32-frame stack and actual mappings were saved.
This is stack-collection evidence, not a successful extension import.

See [terminal check](terminal_audit.json), [raw report](native_backtrace.json),
[stack and mappings](native_backtrace.log), [commands](commands.gdb), and
[byte-identical import script](import_check.py).

The actual process mapped pp libstdc++.so.6.0.34/libgcc_s, whereas the prior
standalone ldd recorded system libstdc++.so.6.0.28. Different paths alone do
not prove ABI failure. Read-only call-site symbolization is in progress.
Run allowance used up; no continue/retry, build, DFN, IDASolve/IC or training.
The original pp environment and all prior artifacts are retained.

## Static linkage follow-up

[ELF/call-site check](native_linkage_audit.json) traces the null-call context
to a versioned std::string PLT slot. The39289 extension exports the matching
name as unversioned WEAK ABS value0. It has12 such zero-valued weakABS
exports (9FUNC/3NOTYPE);the installed wheel has0. No direct extension
relocation or knownPython/JAX capsule entry requires those12 names.

Actual GOT contents/binding decisions were not captured,so causality remains
unproven. A proposed isolated link candidate would localize only these12
names,using the existing three-stage source build with the same GNU9/MKL;it requires a
new method/run allowance approval and has not been linked or imported.

The raw GDB map log keeps its original trailing whitespace and SHA. An exact-file
.gitattributes whitespace rule preserves those bytes while source/document
whitespace checks remain enabled.
