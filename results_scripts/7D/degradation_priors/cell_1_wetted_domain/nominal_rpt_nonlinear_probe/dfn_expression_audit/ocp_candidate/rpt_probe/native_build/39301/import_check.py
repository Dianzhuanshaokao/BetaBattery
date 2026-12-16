import pathlib
print('before_import', flush=True)
import pybammsolvers
print('after_import', flush=True)
assert pybammsolvers.__version__ == '0.6.0'
assert pathlib.Path(pybammsolvers.__file__).resolve() == pathlib.Path('/home/zxsun/BetaBattery/results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/native_build/39289/python/pybammsolvers/__init__.py').resolve()
print('after_version', flush=True)
assert pathlib.Path(pybammsolvers.idaklu.__file__).resolve() == pathlib.Path('/home/zxsun/BetaBattery/results/degradation_priors/cell_1_wetted_domain/nominal_rpt_nonlinear_probe/dfn_expression_audit/ocp_candidate/rpt_probe/native_build/39289/python/pybammsolvers/idaklu.cpython-311-x86_64-linux-gnu.so').resolve()
assert hasattr(pybammsolvers.idaklu.solution, 'error_test_snapshot')
print('after_property', flush=True)