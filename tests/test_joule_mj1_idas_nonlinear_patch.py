"""Static contract checks for the isolated IDAS rate-rejection patch."""
from pathlib import Path
import re
import subprocess


PATCH_PATH = (
    Path(__file__).resolve().parents[1]
    / "src/degradation/joule_mj1_idas_nonlinear_diagnostic.patch"
)
EXPECTED_SOURCES = {
    "src/idas/idas.c",
    "src/idas/idas_nls.c",
    "src/idas/idas_impl.h",
}


def patch_text():
    return PATCH_PATH.read_text()


def patch_targets(patch):
    return {
        left
        for left, right in re.findall(
            r"^diff --git a/(\S+) b/(\S+)$", patch, re.MULTILINE
        )
        if left == right
    }


def added_lines(patch):
    return "\n".join(
        line[1:]
        for line in patch.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )


def test_patch_targets_only_the_three_private_idas_sources():
    patch = patch_text()

    assert patch_targets(patch) == EXPECTED_SOURCES
    assert "include/idas/idas.h" not in patch
    assert "pybammsolvers" not in patch


def test_git_apply_accepts_the_patch_syntax_without_modifying_files():
    result = subprocess.run(
        ["git", "apply", "--numstat", str(PATCH_PATH)],
        cwd=PATCH_PATH.parents[2],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert len(result.stdout.splitlines()) == len(EXPECTED_SOURCES)


def test_rate_observer_is_bounded_nonowning_private_tail_storage():
    patch = patch_text()

    assert "typedef struct IDANlsRateRejection" in patch
    assert "IDANlsRateRejection* ida_nls_rate_rejection;" in patch
    assert "#define IDA_NLS_RATE_MAX_STATES IDA_ERROR_TEST_SNAPSHOT_MAX_STATES" in patch
    assert "IDA_mem->ida_nls_rate_rejection = NULL;" in patch

    struct_tail = patch.index("}* IDAMem;")
    pointer_decl = patch.index("IDANlsRateRejection* ida_nls_rate_rejection;")
    assert struct_tail - pointer_decl < 240

    call = patch.index("nflag = IDANls(IDA_mem);")
    attach = patch.index("IDA_mem->ida_nls_rate_rejection =", call - 500)
    detach = patch.index("IDA_mem->ida_nls_rate_rejection = NULL;", call)
    assert attach < call < detach


def test_callback_records_only_existing_rate_test_values_and_resets_attempt():
    patch = patch_text()
    added = added_lines(patch)

    assert "if (m == 0)" in patch
    assert "snapshot->active = SUNFALSE;" in added
    assert "snapshot->active = SUNTRUE;" in added
    assert "snapshot->iteration = iteration;" in added
    for field, source in (
        ("current_norm", "delnrm"),
        ("initial_norm", "IDA_mem->ida_oldnrm"),
        ("rate", "rate"),
        ("threshold", "RATEMAX"),
        ("tolerance", "tol"),
    ):
        assert f"snapshot->{field} = {source};" in added

    assert "idaNlsCaptureRateRejection" in added
    assert "if (rate > RATEMAX)" in patch
    assert "return (SUN_NLS_CONV_RECVR);" in patch
    assert "N_VWrmsNorm(" not in added
    assert "nls_res(" not in added
    assert "idaNlsResidual(" not in added
    assert "errno = saved_errno" in added


def test_nested_wire_schema_is_null_unless_same_call_raw_902_matches_iteration():
    patch = patch_text()
    added = added_lines(patch)

    assert r'\"rate_rejection\":' in patch
    for field in (
        "capture_status",
        "iteration",
        "current_norm",
        "initial_norm",
        "rate",
        "threshold",
        "tolerance",
        "state_count",
        "delta",
        "ewt",
        "nonfinite_counts",
    ):
        assert f'\\"{field}\\":' in patch

    assert "snapshot->raw_nflag == 902" in added
    assert "snapshot->rate_rejection.iteration ==" in added
    assert "snapshot->nls_current_iteration - 1" in added
    assert "snapshot->nls_iteration_getter_flag == 0" in added
    for status in (
        "captured",
        "state_limit",
        "vector_unavailable",
        "unsupported_configuration",
    ):
        assert f'"{status}"' in patch
    assert r'\"rate_rejection\":' in patch


def _worst_case_line():
    """Upper-bound the exact compact JSON layout for five full-size arrays."""
    value = "-1.7976931348623157e+308"
    vector = "[" + ",".join([value] * 512) + "]"
    nested = (
        '{"capture_status":"captured","iteration":2147483647,'
        f'"current_norm":{value},"initial_norm":{value},"rate":{value},'
        f'"threshold":{value},"tolerance":{value},"state_count":512,'
        f'"delta":{vector},"ewt":{vector},'
        '"nonfinite_counts":{"current_norm":0,"initial_norm":0,'
        '"rate":0,"threshold":0,"tolerance":0,"delta":0,"ewt":0}}'
    )
    return (
        'BETABATTERY_IDAS_NLS_FAILURE '
        '{"schema_version":1,"kind":"idas_nls_failure",'
        '"solve_call_id":9223372036854775807,"terminal_flag":-2147483648,'
        '"raw_nflag":902,"nls_current_iteration":2147483647,'
        '"nls_iteration_getter_flag":0,'
        f'"tn":{value},"h":{value},"order":2147483647,"cj":{value},'
        '"state_count":512,"capture_status":"captured",'
        f'"predictor_y":{vector},"predictor_yp":{vector},'
        f'"correction":{vector},'
        '"nonfinite_counts":{"tn":0,"h":0,"cj":0,"predictor_y":0,'
        f'"predictor_yp":0,"correction":0}},"rate_rejection":{nested}'
        '}\n'
    )


def test_64k_line_holds_five_worst_case_512_value_arrays_without_partial_write():
    patch = patch_text()
    line = _worst_case_line().encode("ascii")

    assert "#define IDA_NLS_FAILURE_LINE_CAP 65536" in patch
    assert len(line) < 65536
    assert len(line) == 64914

    start = patch.index("static void IDAEmitNlsFailure(")
    end = patch.index("static void IDARestore(", start)
    emitter = patch[start:end]
    assert "char line[IDA_NLS_FAILURE_LINE_CAP];" in emitter
    assert emitter.index("fwrite(line, 1, used, stderr)") > emitter.rindex(
        "IDA_NLS_FAILURE_LINE_CAP"
    )
    assert "goto done;" in emitter
    assert emitter.count("fwrite(") == 1
