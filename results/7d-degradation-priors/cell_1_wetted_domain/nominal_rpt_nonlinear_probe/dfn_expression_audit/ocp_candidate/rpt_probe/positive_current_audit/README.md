# Positive auxiliary-current static checks

Each Slurm job has one directory. Retain reports and failures for reproduction; never overwrite previous runs. These checks do not integrate or resume a state.

## 39390

`39390` is a closed `FAILED/1:0` check on `c10` (5 s, 4 CPUs, 20 allocated CPU seconds). Baseline and candidate four-step reconstructions were both entered; each produced three discretised step models. The first exception occurred while reading a positive output: the helper directly evaluated an unprocessed PyBaMM `FunctionParameter`. The equation/dependency prechecks had been reached, but no comparison report was published. See [terminal check](39390/terminal_audit.json), [summary](39390/summary.json), and [source manifest](39390/source_manifest.json). The configuration approval is now closed; a reader fix and any new execution require a separate run allowance.

39391修正输出读取后完成同点静态比较，185→180、RHS152/保留g28及正极输出exact；运行额度已用完，0积分/IC/RPT/M。见[39391报告](39391/README.md)。
