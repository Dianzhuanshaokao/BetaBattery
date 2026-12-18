# Isolated native observer builds

## 39283 historical output

39283 failed during SUNDIALS LAPACK discovery. SuiteSparse configured, built
and installed; SUNDIALS/extension compilation and import were not reached.
The run allowance is used up. See [terminal check](terminal_audit.json).

The existing `source/`, `build/`, `prefix/`, `python/` and `logs/` belong to
39283 and are retained in place. There is no successful `build_manifest.json`.
These outputs are not inputs to a retry or a qualified native environment.

## Subsequent independently approved builds

The Slurm entry takes CONFIG and OUTPUT_ROOT and writes to
`OUTPUT_ROOT/<SLURM_JOB_ID>/`, with fresh source/build/prefix/python trees.
Use this directory as OUTPUT_ROOT. Existing outputs are never overwritten.
Each run creates its own README and, only on success, a build manifest with
commands and source/tool/binary/dependency hashes.

A build approves one import/version/property check, no DFN, IDASolve/IC or
training. Nothing is installed into the original `pp` environment.

## 39289 independent build

[39289 check](39289/terminal_audit.json): all three build stages linked, but
the only import/property check failed; run allowance used up. LAPACK real linking
succeeded. The extension remains unqualified for use; no solver was called.

## 39295 independent import diagnostic

[39295 check](39295/terminal_audit.json): dependencies resolved, then the only
import failed with SIGSEGV (-11) before version/property checks. Run allowance used up;
no build or solver call. The exact native frame is still missing.

## 39299 independent GDB attempt

[39299 check](39299/terminal_audit.json): GDB8.2 rejected a whitespace-bearing
`-c` argument before starting the inferior. Run allowance used up;0import/stack/solver.
The script-file argv correction is mock-tested, not executed.

## 39301 completed bounded stack collection

[39301 check](39301/terminal_audit.json): one inferior/import SIGSEGV,
PC0 with std::string/extension initialization frames and actual mappings.
The diagnostic completed and run allowance used up;extension import remains failed.
No build or solver ran.

## corrected-trial C-only构建39449（完成并用完运行额度）

方法与组件已获批准，入口`2b80c8c`在既有builder/Slurm增加独立`corrected_trial_build`模式；同一权威JSON的`positive_current_candidate.corrected_trial_observer.execution_approved=false`。仅拟编译隔离IDAS shared目标与静态导出核查，0import/DFN/IC/积分/训练，不复用历史运行额度；独立39449现已完成C-only构建和静态导出核验，525项公开定义一致，0导入/DFN/IC/积分；运行ABI/数值等价仍未验证，见[39449结果](39449/README.md)。状态与独立运行额度提案见[统一准备记录](../native_error_test_readiness.json)，试探态语义见[阶段入口](../positive_current_tail/failure_context/native_error_test/README.md)。
