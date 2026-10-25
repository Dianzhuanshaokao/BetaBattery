set pagination off
set confirm off
set startup-with-shell off
set disable-randomization off
set auto-load off
handle SIGSEGV stop print nopass
set environment LD_LIBRARY_PATH /home/zxsun/BetaBattery/results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/native_build/39289/prefix/lib:/home/zxsun/miniconda3/envs/pp/lib/python3.11/site-packages/casadi:/opt/pub/toolkits/intel/2020u4/compilers_and_libraries_2020.4.304/linux/tbb/lib/intel64_lin/gcc4.7:/opt/pub/toolkits/intel/2020u4/compilers_and_libraries_2020.4.304/linux/compiler/lib/intel64_lin:/opt/pub/toolkits/intel/2020u4/compilers_and_libraries_2020.4.304/linux/mkl/lib/intel64_lin
set environment PYTHONPATH /home/zxsun/BetaBattery/results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/native_build/39289/python:src:.
set environment PYTHONDONTWRITEBYTECODE 1
unset environment GUILE_LOAD_PATH
unset environment GUILE_LOAD_COMPILED_PATH
unset environment GUILE_AUTO_COMPILE
run
printf "NATIVE_BACKTRACE_BEGIN\n"
thread apply all bt 32
info sharedlibrary
info proc mappings
printf "NATIVE_BACKTRACE_END\n"
quit
