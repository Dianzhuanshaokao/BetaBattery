# IDAKLU Native Backtrace

One SHA-bound GDB import run. A captured native stack is diagnostic evidence, not an extension acceptance or physical result.

## 39299 terminal result

FAILED/2:0 after5s; run allowance used up. GDB returned1 before starting the inferior:
`run` rejected the multiline Python `-c` argument because it contains whitespace
while startup-with-shell is off. No import, SIGSEGV, native stack or mappings
were observed. Input verification completed before GDB launch.

See [terminal check](terminal_audit.json), [raw report](native_backtrace.json),
[raw log](native_backtrace.log) and [commands](commands.gdb).
The correction writes the same code bytes into a new run-owned script file,
without enabling a shell or modifying the source binary/library environment.
Only mock regression has exercised the correction; a new run needs approval.
