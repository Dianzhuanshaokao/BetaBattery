"""Export pinned sources and build the isolated IDAS observer extension.

The command requires a separately approved build contract and CPUcompute job.
It writes only to a new output directory, never installs into ``pp``, and makes
one import/property check without calling a solver or constructing a DFN.
"""

from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_COMMITS = {
    "pybammsolvers": "6134cd973b06498bd54d0399cb41fa84f9d493c9",
    "sundials": "e941546af1a5b5e492dcac0a1872540e9961c556",
    "suitesparse": "d3c4926d2c47fd6ae558e898bfc072ade210a2a1",
}
PATCH_PATH = "src/degradation/joule_mj1_idas_error_test.patch"
SOURCE_MANIFEST_PATH = "src/degradation/joule_mj1_idas_error_test_sources.sha256"
NINJA_VERSION = "1.11.1.git.kitware.jobserver-1"
SYMBOL_LOCALIZATION_POLICY = "localize_registered_zero_weak_abs_only"
IMPORT_DIAGNOSTIC_RESOURCES = dict(partition="CPUcompute", cpus=4, time_limit="01:00:00", requeue=False)
IMPORT_DIAGNOSTIC_SCOPE = dict(extension_import_checks=1, configures=0, compilations=0, installs=0,
    dfn_builds=0, integrations=0, consistent_initialisation_solves=0, training=0,
    retry_or_replacement=False, pip_install_into_pp=False)
NATIVE_BACKTRACE_SCOPE = dict(inferior_starts=1, extension_import_checks=1, frames_per_thread=32,
    continue_after_stop=False, existing_process_attach=False, configures=0, compilations=0,
    installs=0, dfn_builds=0, integrations=0, consistent_initialisation_solves=0,
    training=0, retry_or_replacement=False)
PATCHED_SOURCE_BLOBS = (
    ("pybammsolvers", "src/pybammsolvers/idaklu.cpp"),
    ("pybammsolvers", "src/pybammsolvers/idaklu_source/IDAKLUSolverOpenMP.inl"),
    ("pybammsolvers", "src/pybammsolvers/idaklu_source/Options.cpp"),
    ("pybammsolvers", "src/pybammsolvers/idaklu_source/Options.hpp"),
    ("pybammsolvers", "src/pybammsolvers/idaklu_source/Solution.hpp"),
    ("pybammsolvers", "src/pybammsolvers/idaklu_source/SolutionData.hpp"),
    ("sundials", "include/idas/idas.h"),
    ("sundials", "src/idas/idas.c"),
    ("sundials", "src/idas/idas_impl.h"),
    ("sundials", "src/idas/idas_io.c"),
)

RESOURCES = dict(partition="CPUcompute", cpus=4, time_limit="04:00:00", requeue=False)
BUILD_SCOPE = dict(isolated_prefix_only=True, source_exports_each=1, configure_each=1,
    build_each=1, install_suitesparse_and_sundials_each=1, extension_import_checks=1,
    retry_or_replacement=False, dfn_builds=0, integrations=0,
    consistent_initialisation_solves=0, training=0, pip_install_into_pp=False)
OBSERVER = {
    "opt_in_environment": {"PYBAMMSOLVERS_CAPTURE_IDAS_ERROR_TEST": "1"},
    "default_enabled": False, "state_limit": 512,
    "supported_branch": "main_state only; quadrature and all sensitivities unsupported",
    "retention": "last rejection within the final IDASolve call; clear at each call entry",
    "native_and_outer_flags_separate": True,
    "norm": "ck * WRMS(ee,ewt,id_mask); denominator full state count",
    "error_test_failures": "ida_netf+1 since IDAInit/IDAReInit, not local step nef",
    "report_interpretation": "error contributions are not physical acceptance or standalone root-cause proof",
}
BUILD_BACKEND = dict(compiler_module="gnu9/9.3.0", blas_lapack_module="mkl/2020.4",
    blas_vendor="Intel10_64lp_seq", blas_integer_size=4, python_major_minor="3.11",
    casadi_version="3.7.2", sundials_index_size=32, generator="Ninja",
    lapack_discovery="explicit_mkl_gnu_lp64_hint",
    old_wheel_binary_equivalence_verified=False)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha256(path: Path) -> str:
    return _sha256(path.read_bytes())


def _gdb_tree_sha256(root: Path) -> str:
    root = root.resolve(strict=True)
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def pybind11_tree_sha256(package_root: Path) -> str:
    """Hash sorted POSIX relative paths and SHA-256(file bytes), excluding caches."""
    root = package_root.resolve(strict=True)
    digest = hashlib.sha256()
    paths = sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.relative_to(root).parts)
    for path in paths:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _validate_contract(config: dict) -> None:
    if type(config.get("build_approved")) is not bool or config["build_approved"] is not True:
        raise ValueError("build_approved must be true before source or output access")
    auth = config.get("build_authorization")
    if not isinstance(auth, dict) or any(type(auth.get(k)) is not str or not auth[k].strip() for k in ("source", "scope")):
        raise ValueError("build_authorization requires nonempty source and scope")
    if config.get("budget_consumed") is not False:
        raise ValueError("native observer build budget is already consumed")
    if config.get("purpose") != "cell_1_native_error_test_observer_build":
        raise ValueError("build purpose differs")
    method = config.get("method_authorization")
    if (config.get("method_approved") is not True or not isinstance(method, dict)
            or type(method.get("source")) is not str or type(method.get("scope")) is not str
            or not method["source"].strip() or not method["scope"].strip()):
        raise ValueError("observer method approval is missing")
    if config.get("source_commits") != SOURCE_COMMITS:
        raise ValueError("source commits differ from the pinned build contract")
    if config.get("patch") != PATCH_PATH or config.get("source_manifest") != SOURCE_MANIFEST_PATH:
        raise ValueError("patch or source manifest path differs")
    if config.get("resources") != RESOURCES or config.get("build_scope") != BUILD_SCOPE:
        raise ValueError("build resource or command scope differs")
    if config.get("observer") != OBSERVER or config.get("build_backend") != BUILD_BACKEND:
        raise ValueError("observer or backend contract differs")
    if (config.get("cmake_version") != "3.27.9" or config.get("pybind11_version") != "3.0.1"
            or config.get("ninja_version") != NINJA_VERSION):
        raise ValueError("CMake, Ninja, or pybind11 version differs from the pinned tools")
    for key in ("patch_sha256", "source_manifest_sha256", "cmake_sha256", "pybind11_tree_sha256",
                "ninja_sha256", "lapack_probe_library_sha256"):
        value = config.get(key)
        if type(value) is not str or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise ValueError(f"{key} must be a lowercase SHA-256 digest")
    localization = config.get("symbol_localization")
    if localization is not None:
        if not isinstance(localization, dict):
            raise ValueError("symbol_localization must be an object")
        if localization.get("approved") is not True or localization.get("policy") != SYMBOL_LOCALIZATION_POLICY:
            raise ValueError("symbol_localization approval or policy differs")
        authorization = localization.get("authorization")
        if not isinstance(authorization, dict) or any(
            type(authorization.get(key)) is not str or not authorization[key].strip()
            for key in ("source", "scope")
        ):
            raise ValueError("symbol_localization.authorization requires source and scope")
        if localization.get("expected_symbol_count") != 12 or localization.get("loader_debug") != "bindings":
            raise ValueError("symbol localization count or loader-debug setting differs")
        for key in ("audit_sha256", "script_sha256"):
            value = localization.get(key)
            if type(value) is not str or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
                raise ValueError(f"symbol_localization.{key} must be a lowercase SHA-256 digest")
        for key in ("audit", "reference_extension"):
            path = Path(localization.get(key, ""))
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"symbol_localization.{key} must be project-relative")


def _read_config(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read build contract: {error}") from error
    if not isinstance(value, dict):
        raise ValueError("build contract must be a JSON object")
    return value


def _config(path: Path) -> dict:
    value = _read_config(path)
    _validate_contract(value)
    return value


def _validate_import_diagnostic(config: dict) -> dict:
    diagnostic = config.get("import_diagnostic")
    if not isinstance(diagnostic, dict) or diagnostic.get("approved") is not True:
        raise ValueError("import_diagnostic.approved must be true")
    auth = diagnostic.get("authorization")
    if not isinstance(auth, dict) or any(
        type(auth.get(key)) is not str or not auth[key].strip() for key in ("source", "scope")
    ):
        raise ValueError("import_diagnostic.authorization requires source and scope")
    if diagnostic.get("budget_consumed") is not False:
        raise ValueError("import_diagnostic.budget_consumed must be false")
    if diagnostic.get("resources") != IMPORT_DIAGNOSTIC_RESOURCES or diagnostic.get("scope") != IMPORT_DIAGNOSTIC_SCOPE:
        raise ValueError("import diagnostic resources or scope differ from the approved contract")
    for key in ("source_terminal_audit_sha256",):
        value = diagnostic.get(key)
        if type(value) is not str or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise ValueError(f"import_diagnostic.{key} must be a lowercase SHA-256 digest")
    artifacts = diagnostic.get("artifact_sha256")
    if not isinstance(artifacts, dict) or len(artifacts) != 28:
        raise ValueError("import_diagnostic.artifact_sha256 must bind the 28 frozen inputs")
    for relative, digest in artifacts.items():
        path = Path(relative)
        if path.is_absolute() or ".." in path.parts or type(digest) is not str or len(digest) != 64:
            raise ValueError("import diagnostic artifact paths and SHA-256 values must be pinned")
    return diagnostic


def _verify_import_artifacts(diagnostic: dict) -> tuple[Path, Path, Path, Path]:
    project = PROJECT_ROOT.resolve(strict=True)
    relative = Path(diagnostic.get("source_build_root", ""))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("import diagnostic source_build_root must be project-relative")
    source = (project / relative).resolve(strict=True)
    if not source.is_dir() or not source.is_relative_to(project):
        raise ValueError("import diagnostic source build root must be inside the project")
    audit = source / "terminal_audit.json"
    if _file_sha256(audit) != diagnostic["source_terminal_audit_sha256"]:
        raise ValueError("source terminal audit SHA differs")
    package = source / "python/pybammsolvers"
    library_dir = source / "prefix/lib"
    candidates = list(package.glob("*.py")) + list(package.glob("idaklu*.so")) + list(library_dir.glob("*.so*"))
    actual = {}
    for candidate in candidates:
        resolved = candidate.resolve(strict=True)
        actual[resolved.relative_to(source).as_posix()] = resolved
    expected = diagnostic["artifact_sha256"]
    if set(actual) != set(expected):
        raise ValueError("source artifact file set differs from the 28 SHA-bound inputs")
    for relative, digest in expected.items():
        if _file_sha256(actual[relative]) != digest:
            raise ValueError(f"source artifact SHA differs: {relative}")
    extensions = [path for name, path in actual.items()
                  if name.startswith("python/pybammsolvers/idaklu") and name.endswith(".so")]
    if len(extensions) != 1:
        raise ValueError(f"expected one SHA-bound idaklu extension, found {len(extensions)}")
    return source, audit, package / "__init__.py", extensions[0]


def _save_import_report(path: Path, report: dict) -> None:
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _import_check_code(package_file: Path, extension: Path) -> str:
    return "\n".join((
        "import pathlib", "print('before_import', flush=True)", "import pybammsolvers",
        "print('after_import', flush=True)", "assert pybammsolvers.__version__ == '0.6.0'",
        f"assert pathlib.Path(pybammsolvers.__file__).resolve() == pathlib.Path({str(package_file)!r}).resolve()",
        "print('after_version', flush=True)",
        f"assert pathlib.Path(pybammsolvers.idaklu.__file__).resolve() == pathlib.Path({str(extension)!r}).resolve()",
        "assert hasattr(pybammsolvers.idaklu.solution, 'error_test_snapshot')",
        "print('after_property', flush=True)",
    ))


def _render_local_version_script(symbols: list[str]) -> bytes:
    return ("{\n  local:\n" + "".join(f"    {name};\n" for name in symbols) + "};\n").encode("utf-8")


def _symbol_localization_inputs(config: dict) -> dict | None:
    localization = config.get("symbol_localization")
    if localization is None:
        return None
    audit_path = _asset(localization["audit"])
    audit_bytes = audit_path.read_bytes()
    if _sha256(audit_bytes) != localization["audit_sha256"]:
        raise ValueError("symbol localization audit SHA differs")
    audit = json.loads(audit_bytes.decode("utf-8"))
    reference = _asset(localization["reference_extension"])
    input_extension = audit.get("input_files", {}).get("extension", {})
    if (Path(input_extension.get("path", "")).resolve() != reference
            or _file_sha256(reference) != input_extension.get("sha256")):
        raise ValueError("reference extension differs from the linkage audit")
    records = audit.get("zero_weak_abs_exports", [])
    names = [record.get("name", "") for record in records]
    if (len(names) != localization["expected_symbol_count"] or len(set(names)) != len(names)
            or any(re.fullmatch(r"_[A-Za-z0-9_]+", name) is None for name in names)
            or any(record.get("binding") != "WEAK" or record.get("visibility") != "DEFAULT"
                   or record.get("section") != "ABS" or int(record.get("value", "-1"), 16) != 0
                   for record in records)):
        raise ValueError("audit does not contain the 12 unique zero WEAK ABS names")
    proposed = audit.get("proposed_candidate_not_authorized", {})
    version_script = _render_local_version_script(names)
    if (proposed.get("version_script", "").encode("utf-8") != version_script
            or proposed.get("version_script_sha256") != localization["script_sha256"]
            or _sha256(version_script) != localization["script_sha256"]):
        raise ValueError("localized version script differs from the audited bytes")
    return {"audit_path": audit_path, "audit_sha256": localization["audit_sha256"],
            "audit": audit, "reference_extension": reference, "reference_sha256": input_extension["sha256"],
            "symbols": names, "version_script": version_script, "script_sha256": localization["script_sha256"]}


def _main_import_diagnostic(args, config: dict) -> None:
    diagnostic = _validate_import_diagnostic(config)
    job = _slurm_job(diagnostic)
    source, audit, package_file, extension = _verify_import_artifacts(diagnostic)
    if f"{sys.version_info.major}.{sys.version_info.minor}" != "3.11":
        raise ValueError("import diagnostic requires Python 3.11")
    try:
        casadi_version = metadata.version("casadi")
    except metadata.PackageNotFoundError as error:
        raise ValueError("CasADi metadata is missing from the active pp environment") from error
    if casadi_version != "3.7.2":
        raise ValueError("CasADi version differs from the diagnostic contract")
    casadi_dir = Path(metadata.distribution("casadi").locate_file("casadi")).resolve(strict=True)

    output = Path(args.output_dir).expanduser().resolve()
    if output == source or output.is_relative_to(source):
        raise ValueError("diagnostic output must be outside the SHA-bound source build")
    if output.exists():
        raise ValueError(f"output directory already exists; refusing overwrite: {output}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "README.md").write_text(
        "# IDAKLU Import Diagnostic\n\nRead-only verification of the SHA-bound 39289 extension and one import/property check. No build or solver call is performed.\n",
        encoding="utf-8",
    )
    prefix_lib = source / "prefix/lib"
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        [str(prefix_lib), str(casadi_dir)] + ([env["LD_LIBRARY_PATH"]] if env.get("LD_LIBRARY_PATH") else [])
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [str(source / "python")] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
    )
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    report_path = output / "import_diagnostic.json"
    ldd_path = shutil.which("ldd")
    ldd_command = [ldd_path, str(extension)] if ldd_path else []
    report = {
        "schema_version": 1, "purpose": "39289_extension_import_diagnostic", "status": "prepared",
        "authorization": diagnostic["authorization"], "resources": diagnostic["resources"],
        "scope": diagnostic["scope"], "slurm": job,
        "source_build_root": str(source), "source_terminal_audit": {
            "path": str(audit), "sha256": diagnostic["source_terminal_audit_sha256"]},
        "artifact_sha256": diagnostic["artifact_sha256"], "python": {
            "executable": sys.executable, "version": sys.version.split()[0]},
        "casadi": {"version": casadi_version, "library_dir": str(casadi_dir)},
        "environment": {"loaded_modules": job["loaded_modules"],
                        "LD_LIBRARY_PATH": env["LD_LIBRARY_PATH"], "PYTHONPATH": env["PYTHONPATH"],
                        "PYTHONDONTWRITEBYTECODE": env["PYTHONDONTWRITEBYTECODE"]},
        "ldd": {"executable": ldd_path, "command": ldd_command, "log": str(output / "ldd.log")},
        "import": {}, "commands": [], "extension_import_verified": False,
    }
    if not ldd_path:
        report["status"] = "ldd_unavailable"
        _save_import_report(report_path, report)
        raise RuntimeError("ldd is unavailable; import diagnostic stopped")
    report["commands"].append({"argv": ldd_command, "purpose": "dependency check"})
    _save_import_report(report_path, report)
    try:
        ldd_result = subprocess.run(ldd_command, env=env, capture_output=True, text=True, check=False)
    except OSError as error:
        (output / "ldd.log").write_text(f"launch_error: {error}\n", encoding="utf-8")
        report["ldd"]["launch_error"] = str(error)
        report["status"] = "dependency_check_failed"
        _save_import_report(report_path, report)
        raise RuntimeError(f"ldd dependency check could not launch: {error}") from error
    ldd_output = (ldd_result.stdout or "") + (ldd_result.stderr or "")
    (output / "ldd.log").write_text(ldd_output + f"\nreturncode: {ldd_result.returncode}\n", encoding="utf-8")
    dependencies, unresolved = [], []
    for line in ldd_output.splitlines():
        if "not found" in line:
            unresolved.append(line.strip())
            continue
        match = re.search(r"=>\s+(/\S+)", line) or re.match(r"\s*(/\S+)\s+\(", line)
        if match:
            path = Path(match.group(1)).resolve(strict=False)
            if path.is_file():
                dependencies.append({"path": str(path), "sha256": _file_sha256(path)})
            else:
                unresolved.append(line.strip())
    report["ldd"].update({"returncode": ldd_result.returncode, "output": ldd_output,
                          "dependencies": dependencies, "unresolved": unresolved})
    if ldd_result.returncode or unresolved:
        report["status"] = "dependency_check_failed"
        _save_import_report(report_path, report)
        raise RuntimeError(f"ldd dependency check failed with returncode={ldd_result.returncode}: {unresolved}")

    import_code = _import_check_code(package_file, extension)
    import_command = [sys.executable, "-B", "-u", "-X", "faulthandler", "-c", import_code]
    log_path = output / "import.log"
    report["status"] = "import_started"
    report["commands"].append({"argv": import_command, "cwd": str(output), "log": str(log_path),
                               "purpose": "one import/version/property check"})
    report["import"] = {"command": import_command, "cwd": str(output), "log": str(log_path), "returncode": None}
    _save_import_report(report_path, report)
    try:
        with log_path.open("w", encoding="utf-8") as stream:
            result = subprocess.run(import_command, cwd=output, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, text=True, check=False)
            stream.write(f"\nreturncode: {result.returncode}\n")
    except OSError as error:
        log_path.write_text(f"launch_error: {error}\n", encoding="utf-8")
        report["import"]["launch_error"] = str(error)
        report["status"] = "import_launch_failed"
        _save_import_report(report_path, report)
        raise RuntimeError(f"import diagnostic could not launch: {error}") from error
    report["import"]["returncode"] = result.returncode
    report["extension_import_verified"] = result.returncode == 0
    report["status"] = "import_property_verified" if result.returncode == 0 else "import_failed"
    _save_import_report(report_path, report)
    if result.returncode:
        raise RuntimeError(f"import diagnostic failed with returncode={result.returncode}; see {log_path}")


def _validate_native_backtrace(config: dict) -> dict:
    diagnostic = config.get("native_backtrace")
    if not isinstance(diagnostic, dict) or diagnostic.get("approved") is not True:
        raise ValueError("native_backtrace.approved must be true")
    auth = diagnostic.get("authorization")
    if not isinstance(auth, dict) or any(
        type(auth.get(key)) is not str or not auth[key].strip() for key in ("source", "scope")
    ):
        raise ValueError("native_backtrace.authorization requires source and scope")
    if diagnostic.get("budget_consumed") is not False:
        raise ValueError("native_backtrace.budget_consumed must be false")
    if (diagnostic.get("resources") != IMPORT_DIAGNOSTIC_RESOURCES
            or diagnostic.get("scope") != NATIVE_BACKTRACE_SCOPE):
        raise ValueError("native backtrace resources or scope differ from the approved contract")
    for key in ("source_diagnostic_report_sha256", "gdb_tree_sha256", "gdb_binary_sha256"):
        value = diagnostic.get(key)
        if type(value) is not str or len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
            raise ValueError(f"native_backtrace.{key} must be a lowercase SHA-256 digest")
    for key in ("source_diagnostic_report", "gdb_root"):
        path = Path(diagnostic.get(key, ""))
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"native_backtrace.{key} must be project-relative")
    return diagnostic


def _verify_native_inputs(config: dict, diagnostic: dict) -> dict:
    project = PROJECT_ROOT.resolve(strict=True)
    import_config = config.get("import_diagnostic")
    if not isinstance(import_config, dict):
        raise ValueError("frozen import diagnostic contract is missing")
    source, audit, package_file, extension = _verify_import_artifacts(import_config)
    report_path = (project / diagnostic["source_diagnostic_report"]).resolve(strict=True)
    if not report_path.is_relative_to(project) or _file_sha256(report_path) != diagnostic["source_diagnostic_report_sha256"]:
        raise ValueError("source diagnostic report SHA differs")
    source_report = json.loads(report_path.read_text(encoding="utf-8"))
    if (source_report.get("slurm", {}).get("job_id") != "39295"
            or source_report.get("status") != "import_failed"
            or source_report.get("import", {}).get("returncode") != -11
            or source_report.get("extension_import_verified") is not False
            or Path(source_report.get("source_build_root", "")).resolve() != source
            or Path(source_report.get("source_terminal_audit", {}).get("path", "")).resolve() != audit
            or source_report.get("source_terminal_audit", {}).get("sha256") != import_config["source_terminal_audit_sha256"]
            or source_report.get("artifact_sha256") != import_config["artifact_sha256"]
            or source_report.get("ldd", {}).get("returncode") != 0
            or source_report.get("ldd", {}).get("unresolved") != []):
        raise ValueError("source diagnostic report does not match the closed 39295 import record")
    python = source_report.get("python", {})
    executable = python.get("executable", "")
    if (python.get("version") != "3.11.15" or sys.version.split()[0] != "3.11.15"
            or Path(sys.executable).resolve() != Path(executable).resolve()):
        raise ValueError("active Python must match the source report interpreter 3.11.15")
    import_command = source_report.get("import", {}).get("command")
    expected_command = [executable, "-B", "-u", "-X", "faulthandler", "-c",
                        _import_check_code(package_file, extension)]
    if import_command != expected_command:
        raise ValueError("source report import command differs from the SHA-bound property check")
    inferior_environment = source_report.get("environment", {})
    for name in ("LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE"):
        if type(inferior_environment.get(name)) is not str:
            raise ValueError(f"source report omits inferior environment {name}")
    dependencies = source_report.get("ldd", {}).get("dependencies", [])
    if len(dependencies) != 27:
        raise ValueError("source report must bind all 27 resolved shared dependencies")
    for dependency in dependencies:
        path = Path(dependency["path"]).resolve(strict=True)
        if not path.is_file() or _file_sha256(path) != dependency.get("sha256"):
            raise ValueError(f"source dependency SHA differs: {path}")

    gdb_root = (project / diagnostic["gdb_root"]).resolve(strict=True)
    if not gdb_root.is_dir() or not gdb_root.is_relative_to(project):
        raise ValueError("GDB tool root must be inside the project")
    if _gdb_tree_sha256(gdb_root) != diagnostic["gdb_tree_sha256"]:
        raise ValueError("GDB tree SHA differs")
    for relative in ("lib", "share/gdb", "share/guile/2.0", "lib/guile/2.0/ccache"):
        if not (gdb_root / relative).is_dir():
            raise ValueError(f"pinned GDB directory is missing: {relative}")
    gdb_binary = (gdb_root / "bin/gdb").resolve(strict=True)
    if not gdb_binary.is_file() or not os.access(gdb_binary, os.X_OK):
        raise ValueError("pinned GDB binary is not executable")
    if _file_sha256(gdb_binary) != diagnostic["gdb_binary_sha256"]:
        raise ValueError("GDB binary SHA differs")
    return {"source": source, "audit": audit, "package_file": package_file,
            "extension": extension, "source_report_path": report_path,
            "source_report": source_report, "gdb_root": gdb_root, "gdb_binary": gdb_binary}


def _main_native_backtrace(args, config: dict) -> None:
    diagnostic = _validate_native_backtrace(config)
    job = _slurm_job(diagnostic)
    inputs = _verify_native_inputs(config, diagnostic)
    source, gdb_root = inputs["source"], inputs["gdb_root"]
    source_report = inputs["source_report"]
    source_environment = source_report["environment"]
    output = Path(args.output_dir).expanduser().resolve()
    protected = (source, inputs["source_report_path"].parent)
    if any(output == path or output.is_relative_to(path) for path in protected):
        raise ValueError("backtrace output must be outside the frozen 39289/39295 inputs")
    if output.exists():
        raise ValueError(f"output directory already exists; refusing overwrite: {output}")
    output.mkdir(parents=True, exist_ok=False)
    (output / "README.md").write_text(
        "# IDAKLU Native Backtrace\n\nOne SHA-bound GDB import run. A captured native stack is diagnostic evidence, not an extension acceptance or physical result.\n",
        encoding="utf-8",
    )
    commands_file, log_path = output / "commands.gdb", output / "native_backtrace.log"
    commands = ["set pagination off", "set confirm off", "set startup-with-shell off",
        "set disable-randomization off", "set auto-load off", "handle SIGSEGV stop print nopass",
        f"set environment LD_LIBRARY_PATH {source_environment['LD_LIBRARY_PATH']}",
        f"set environment PYTHONPATH {source_environment['PYTHONPATH']}",
        f"set environment PYTHONDONTWRITEBYTECODE {source_environment['PYTHONDONTWRITEBYTECODE']}",
        "unset environment GUILE_LOAD_PATH", "unset environment GUILE_LOAD_COMPILED_PATH",
        "unset environment GUILE_AUTO_COMPILE", "run", 'printf "NATIVE_BACKTRACE_BEGIN\\n"',
        "thread apply all bt 32", "info sharedlibrary", "info proc mappings",
        'printf "NATIVE_BACKTRACE_END\\n"', "quit"]
    commands_file.write_text("\n".join(commands) + "\n", encoding="utf-8")
    gdb_env = os.environ.copy()
    gdb_env["LD_LIBRARY_PATH"] = str(gdb_root / "lib")
    gdb_env["GUILE_LOAD_PATH"] = str(gdb_root / "share/guile/2.0")
    gdb_env["GUILE_LOAD_COMPILED_PATH"] = str(gdb_root / "lib/guile/2.0/ccache")
    gdb_env["GUILE_AUTO_COMPILE"] = "0"
    gdb_env["PYTHONDONTWRITEBYTECODE"] = "1"
    gdb_env.pop("PYTHONPATH", None)
    source_import_command = source_report["import"]["command"]
    import_code_bytes = source_import_command[-1].encode("utf-8")
    import_script = output / "import_check.py"
    import_script.write_bytes(import_code_bytes)
    inferior_command = source_import_command[:-2] + [str(import_script)]
    gdb_command = [str(inputs["gdb_binary"]), "--nx", "--nh", "--batch",
        f"--data-directory={gdb_root / 'share/gdb'}", "-x", str(commands_file),
        "--args", *inferior_command]
    report_path = output / "native_backtrace.json"
    report = {"schema_version": 1, "purpose": "39289_native_backtrace", "status": "prepared",
        "authorization": diagnostic["authorization"], "resources": diagnostic["resources"],
        "scope": diagnostic["scope"], "slurm": job, "source_job_id": "39295",
        "source_diagnostic_report": {"path": str(inputs["source_report_path"]),
                                      "sha256": diagnostic["source_diagnostic_report_sha256"]},
        "source_build_root": str(source), "source_terminal_audit": {
            "path": str(inputs["audit"]), "sha256": config["import_diagnostic"]["source_terminal_audit_sha256"]},
        "artifact_sha256": config["import_diagnostic"]["artifact_sha256"],
        "source_dependency_sha256": source_report["ldd"]["dependencies"],
        "source_import_command": source_import_command,
        "inferior_command": inferior_command,
        "import_check_script": {"path": str(import_script), "sha256": _sha256(import_code_bytes),
                                "size_bytes": len(import_code_bytes)},
        "command_derivation": "replace source -c code pair with script path; preserve the exact UTF-8 code bytes",
        "gdb": {"root": str(gdb_root), "tree_sha256": diagnostic["gdb_tree_sha256"],
                "binary": str(inputs["gdb_binary"]), "binary_sha256": diagnostic["gdb_binary_sha256"],
                "data_directory": str(gdb_root / "share/gdb")},
        "gdb_environment": {name: gdb_env[name] for name in (
            "LD_LIBRARY_PATH", "GUILE_LOAD_PATH", "GUILE_LOAD_COMPILED_PATH", "GUILE_AUTO_COMPILE",
            "PYTHONDONTWRITEBYTECODE")},
        "inferior_environment": {name: source_environment[name] for name in (
            "LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE")},
        "commands_file": str(commands_file), "commands": commands,
        "gdb_command": gdb_command, "gdb_cwd": str(output),
        "gdb_returncode": None, "inferior_signal": None,
        "extension_import_verified": False, "physical_acceptance": False}
    _save_import_report(report_path, report)
    try:
        with log_path.open("w", encoding="utf-8") as stream:
            result = subprocess.run(gdb_command, cwd=output, env=gdb_env, stdout=stream,
                                    stderr=subprocess.STDOUT, text=True, check=False)
            stream.write(f"\ngdb_returncode: {result.returncode}\n")
    except OSError as error:
        log_path.write_text(f"launch_error: {error}\n", encoding="utf-8")
        report["status"] = "gdb_launch_failed"
        report["launch_error"] = str(error)
        _save_import_report(report_path, report)
        raise RuntimeError(f"GDB backtrace could not launch: {error}") from error
    output_text = log_path.read_text(encoding="utf-8", errors="replace")
    signal = bool(re.search(r"(?:Program received signal|Thread .* received signal)\s+SIGSEGV", output_text))
    begin, end = output_text.find("NATIVE_BACKTRACE_BEGIN"), output_text.find("NATIVE_BACKTRACE_END")
    has_frame = re.search(r"(?m)^\s*#\d+\s", output_text) is not None
    captured = result.returncode == 0 and signal and begin >= 0 and end > begin and has_frame
    report["gdb_returncode"] = result.returncode
    report["inferior_signal"] = "SIGSEGV" if signal else None
    report["stack_frame_detected"] = has_frame
    report["status"] = "backtrace_captured" if captured else (
        "gdb_failed" if result.returncode else "backtrace_not_captured")
    report["extension_import_verified"] = False
    report["physical_acceptance"] = False
    _save_import_report(report_path, report)
    if not captured:
        raise RuntimeError(f"GDB backtrace was not captured; returncode={result.returncode}; see {log_path}")


def _asset(relative: str) -> Path:
    root = PROJECT_ROOT.resolve(strict=True)
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("contract assets must use project-relative paths")
    resolved = (root / path).resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("contract asset must be a file inside the project")
    return resolved


def _capture(command: list[str], records: list[dict], *, text: bool = True, env=None):
    records.append({"argv": command, "cwd": None})
    result = subprocess.run(command, capture_output=True, text=text, env=env, check=False)
    if result.returncode:
        error = result.stderr.decode(errors="replace") if isinstance(result.stderr, bytes) else result.stderr
        raise RuntimeError(f"command failed: {' '.join(command)}\n{error}")
    return result.stdout


def _verify_assets_and_sources(config: dict, roots: dict[str, Path], patch: Path,
                               manifest: Path, records: list[dict]) -> dict:
    patch_bytes, manifest_bytes = patch.read_bytes(), manifest.read_bytes()
    patch_sha, manifest_sha = _sha256(patch_bytes), _sha256(manifest_bytes)
    if patch_sha != config["patch_sha256"] or manifest_sha != config["source_manifest_sha256"]:
        raise ValueError("patch or source manifest SHA differs from the contract")
    source_hashes = {}
    for line in manifest_bytes.decode("utf-8").splitlines():
        fields = line.strip().split(None, 1)
        if len(fields) == 2 and not fields[0].startswith("#") and ":" in fields[1]:
            source_hashes[fields[1]] = fields[0]
    if source_hashes.get(f"patch:{PATCH_PATH}") != patch_sha:
        raise ValueError("source manifest patch SHA differs")

    git = shutil.which("git")
    if not git:
        raise ValueError("git is required for pinned source verification")
    for name, commit in SOURCE_COMMITS.items():
        root = roots[name].resolve(strict=True)
        if not root.is_dir():
            raise ValueError(f"{name} source root is not a directory")
        roots[name] = root
        actual = str(_capture([git, "-C", str(root), "rev-parse", "HEAD"], records)).strip()
        if actual != commit:
            raise ValueError(f"{name} source HEAD differs from the pinned commit")

    verified = {}
    for repository, relative in PATCHED_SOURCE_BLOBS:
        label = f"{repository}:{relative}"
        expected = source_hashes.get(label)
        if expected is None:
            raise ValueError(f"source manifest omits {label}")
        blob = _capture([git, "-C", str(roots[repository]), "show",
                         f"{SOURCE_COMMITS[repository]}:{relative}"], records, text=False)
        actual = _sha256(blob)
        if actual != expected:
            raise ValueError(f"pristine source SHA differs: {label}")
        verified[label] = actual
    return {"source_commits": SOURCE_COMMITS.copy(), "patch_sha256": patch_sha,
            "source_manifest_sha256": manifest_sha, "source_blob_sha256": verified}


def _toolchain(args, config: dict, records: list[dict]) -> dict:
    cmake = Path(args.cmake).resolve(strict=True)
    if not cmake.is_file() or not os.access(cmake, os.X_OK):
        raise ValueError("--cmake must point to an executable file")
    if _file_sha256(cmake) != config["cmake_sha256"]:
        raise ValueError("CMake binary SHA differs")
    cmake_text = str(_capture([str(cmake), "--version"], records))
    match = re.search(r"^cmake version ([0-9.]+)", cmake_text, re.MULTILINE)
    if match is None or match.group(1) != config["cmake_version"]:
        raise ValueError("CMake version differs")

    pybind_dir = Path(args.pybind11_dir).resolve(strict=True)
    version_file = pybind_dir / "pybind11ConfigVersion.cmake"
    config_file = pybind_dir / "pybind11Config.cmake"
    if not version_file.is_file() or not config_file.is_file():
        raise ValueError("--pybind11-dir must contain the pinned CMake package")
    match = re.search(r'PACKAGE_VERSION\s+"([^"]+)"', version_file.read_text(encoding="utf-8"))
    if match is None or match.group(1) != config["pybind11_version"]:
        raise ValueError("pybind11 package version differs")
    pybind_root = pybind_dir.parents[2]
    tree_sha = pybind11_tree_sha256(pybind_root)
    if tree_sha != config["pybind11_tree_sha256"]:
        raise ValueError("pybind11 package tree SHA differs")

    ninja = Path(args.ninja).resolve(strict=True)
    if not ninja.is_file() or not os.access(ninja, os.X_OK):
        raise ValueError("--ninja must point to an executable file")
    ninja_sha = _file_sha256(ninja)
    if ninja_sha != config["ninja_sha256"]:
        raise ValueError("Ninja binary SHA differs")
    ninja_text = str(_capture([str(ninja), "--version"], records)).strip()
    if ninja_text != config["ninja_version"]:
        raise ValueError("Ninja version differs")

    mklroot_value = os.environ.get("MKLROOT")
    if not mklroot_value:
        raise ValueError("MKLROOT is required for the pinned GNU LP64 LAPACK probe")
    mklroot = Path(mklroot_value).resolve(strict=True)
    lapack_probe_library = (mklroot / "lib/intel64/libmkl_gf_lp64.so").resolve(strict=True)
    if not lapack_probe_library.is_file():
        raise ValueError("MKLROOT does not contain lib/intel64/libmkl_gf_lp64.so")
    lapack_probe_sha = _file_sha256(lapack_probe_library)
    if lapack_probe_sha != config["lapack_probe_library_sha256"]:
        raise ValueError("GNU LP64 MKL LAPACK probe library SHA differs")

    cc = shutil.which(os.environ.get("CC", "cc"))
    cxx = shutil.which(os.environ.get("CXX", "c++"))
    ldd = shutil.which("ldd")
    missing = [name for name, path in (("C compiler", cc), ("C++ compiler", cxx), ("ldd", ldd)) if not path]
    if missing:
        raise ValueError("required build tools unavailable: " + ", ".join(missing))
    compiler_versions = {name: str(_capture([path, "--version"], records)).splitlines()[0]
                         for name, path in (("cc", cc), ("cxx", cxx))}
    if f"{sys.version_info.major}.{sys.version_info.minor}" != config["build_backend"]["python_major_minor"]:
        raise ValueError("active Python major/minor differs from the build contract")
    try:
        casadi = metadata.version("casadi")
    except metadata.PackageNotFoundError as error:
        raise ValueError("CasADi metadata is missing from the active pp environment") from error
    if casadi != config["build_backend"]["casadi_version"]:
        raise ValueError("CasADi version differs from the build contract")
    casadi_dir = Path(metadata.distribution("casadi").locate_file("casadi")).resolve(strict=True)
    tools = {"cmake": cmake, "cmake_version": config["cmake_version"],
            "ninja": ninja, "ninja_version": config["ninja_version"], "ninja_sha256": ninja_sha,
            "lapack_probe_library": lapack_probe_library,
            "lapack_probe_library_sha256": lapack_probe_sha,
            "pybind_dir": pybind_dir, "pybind_version": config["pybind11_version"],
            "pybind_tree_sha256": tree_sha, "cc": Path(cc).resolve(), "cxx": Path(cxx).resolve(),
            "compiler_versions": compiler_versions, "casadi_version": casadi,
            "casadi_library_dir": casadi_dir,
            "ldd": Path(ldd).resolve(),
            "git": Path(shutil.which("git")).resolve()}
    if config.get("symbol_localization") is not None:
        readelf_path = shutil.which("readelf")
        if not readelf_path:
            raise ValueError("required build tool unavailable: readelf")
        readelf = Path(readelf_path).resolve(strict=True)
        if not readelf.is_file() or not os.access(readelf, os.X_OK):
            raise ValueError("readelf must point to an executable file")
        tools["readelf"] = readelf
        tools["readelf_sha256"] = _file_sha256(readelf)
    return tools


def _readelf_dynsyms(readelf: Path, target: Path, log: Path, records: list[dict]) -> dict:
    command = [str(readelf), "--dyn-syms", "--wide", str(target)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        output = (result.stdout or "") + (result.stderr or "")
        returncode = result.returncode
    except OSError as error:
        output, returncode = f"launch_error: {error}\n", None
    log.write_text(output + f"\nreturncode: {returncode}\n", encoding="utf-8")
    records.append({"argv": command, "log": str(log), "returncode": returncode})
    return {"command": command, "log": str(log), "returncode": returncode, "output": output}


def _parse_dynsyms(output: str) -> list[dict]:
    symbols = []
    for line in output.splitlines():
        fields = line.split(None, 7)
        if len(fields) >= 7 and fields[0].endswith(":") and fields[0][:-1].isdigit():
            name = fields[7].strip() if len(fields) > 7 else ""
            if name:
                symbols.append({"value": fields[1], "type": fields[3], "binding": fields[4],
                                "visibility": fields[5], "section": fields[6], "name": name})
    return symbols


def _is_public_defined(symbol: dict) -> bool:
    return (symbol["section"] not in ("UND", "UNDEF") and symbol["binding"] != "LOCAL"
            and symbol["visibility"] in ("DEFAULT", "PROTECTED"))


def _check_localized_exports(names: list[str], reference: list[dict], candidate: list[dict]) -> dict:
    targets = set(names)
    reference_zero_weak_abs = [symbol for symbol in reference if symbol["name"] in targets
        and symbol["binding"] == "WEAK" and symbol["section"] == "ABS"
        and symbol["visibility"] == "DEFAULT" and int(symbol["value"], 16) == 0]
    reference_zero_names = [symbol["name"] for symbol in reference_zero_weak_abs]
    public_reference = [symbol for symbol in reference if _is_public_defined(symbol)]
    public_candidate = [symbol for symbol in candidate if _is_public_defined(symbol)]
    candidate_zero_weak_abs = [symbol for symbol in public_candidate if symbol["binding"] == "WEAK"
        and symbol["section"] == "ABS" and symbol["visibility"] in ("DEFAULT", "PROTECTED")
        and int(symbol["value"], 16) == 0]
    still_public = [symbol["name"] for symbol in public_candidate if symbol["name"] in targets]
    reference_exports = {(s["name"], s["type"], s["binding"], s["visibility"])
                         for s in public_reference if s["name"] not in targets}
    candidate_exports = {(s["name"], s["type"], s["binding"], s["visibility"])
                         for s in public_candidate if s["name"] not in targets}
    pyinit = [s for s in candidate if s["name"] == "PyInit_idaklu"
              and s["section"] not in ("UND", "UNDEF") and int(s["value"], 16) != 0]
    issues = []
    if sorted(reference_zero_names) != sorted(names):
        issues.append("reference dynsym does not contain exactly the audited zero WEAK ABS symbols")
    if candidate_zero_weak_abs:
        issues.append("candidate still has public zero WEAK ABS symbols")
    if still_public:
        issues.append("localized names remain public exports")
    if reference_exports != candidate_exports:
        issues.append("non-target public defined export set changed")
    if not pyinit:
        issues.append("PyInit_idaklu is not defined with a nonzero value")
    rows = lambda exports: [dict(name=n, type=t, binding=b, visibility=v)
                            for n, t, b, v in sorted(exports)]
    return {"accepted": not issues, "issues": issues,
            "reference_zero_weak_abs": sorted(reference_zero_names),
            "candidate_public_zero_weak_abs": [s["name"] for s in candidate_zero_weak_abs],
            "localized_names_still_public": sorted(still_public),
            "reference_non_target_public_defined_exports": rows(reference_exports),
            "candidate_non_target_public_defined_exports": rows(candidate_exports),
            "candidate_pyinit_idaklu_preserved": bool(pyinit)}


def _slurm_job(config: dict) -> dict:
    job_id = os.getenv("SLURM_JOB_ID", "")
    partition, cpus = os.getenv("SLURM_JOB_PARTITION"), os.getenv("SLURM_CPUS_PER_TASK")
    modules = os.getenv("LOADEDMODULES", "").split(":")
    if (not job_id.isdigit() or partition != "CPUcompute" or cpus != "4"
            or "gnu9/9.3.0" not in modules
            or not any(module.startswith("mkl/2020.4") for module in modules)):
        raise ValueError("build requires a CPUcompute Slurm job with 4 CPUs and gnu9/9.3.0+mkl/2020.4")
    return {"job_id": job_id, "partition": partition, "cpus_per_task": 4, "loaded_modules": modules}


def _archive(root: Path, commit: str, prefix: str, source: Path, archives: Path,
             git: Path, records: list[dict]) -> str:
    archive_name = prefix.rstrip("/").replace("/", "_") or "pybammsolvers"
    archive_file = archives / f"{archive_name}.tar"
    command = [str(git), "-C", str(root), "archive", "--format=tar"]
    if prefix:
        command.append(f"--prefix={prefix}")
    command.append(commit)
    records.append({"argv": command, "cwd": None, "archive": str(archive_file)})
    with archive_file.open("wb") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.PIPE, check=False)
    if result.returncode:
        raise RuntimeError(f"git archive failed for {root}")
    sha = _file_sha256(archive_file)
    with tarfile.open(archive_file, "r:") as archive:
        archive.extractall(source, filter="data")
    archive_file.unlink()
    return sha


def _log(command: list[str], cwd: Path, log: Path, records: list[dict], env=None) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as output:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=output,
                                stderr=subprocess.STDOUT, text=True, check=False)
    records.append({"argv": command, "cwd": str(cwd), "log": str(log)})
    if result.returncode:
        raise RuntimeError(f"command failed; see {log}")


def _cmake_configure(cmake: Path, ninja: Path, source: Path, build: Path, prefix: Path,
                     cc: Path, cxx: Path, flags: list[str]) -> list[str]:
    return [str(cmake), "-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}",
            "-S", str(source), "-B", str(build),
            f"-DCMAKE_INSTALL_PREFIX={prefix}", "-DCMAKE_INSTALL_LIBDIR=lib",
            "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
            f"-DCMAKE_BUILD_RPATH={prefix / 'lib'}", f"-DCMAKE_INSTALL_RPATH={prefix / 'lib'}",
            f"-DCMAKE_C_COMPILER={cc}", f"-DCMAKE_CXX_COMPILER={cxx}", *flags]


def _main_build(args, config: dict) -> None:
    job = _slurm_job(config)
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists():
        raise ValueError(f"output directory already exists; refusing overwrite: {output}")
    symbol_inputs = _symbol_localization_inputs(config)
    roots = {"pybammsolvers": Path(args.pybammsolvers_root).expanduser(),
             "sundials": Path(args.sundials_root).expanduser(),
             "suitesparse": Path(args.suitesparse_root).expanduser()}
    patch = _asset(config["patch"])
    manifest = _asset(config["source_manifest"])
    records = []
    verified = _verify_assets_and_sources(config, roots, patch, manifest, records)
    for root in roots.values():
        if output == root or output.is_relative_to(root):
            raise ValueError("output directory must be outside source roots")
    tools = _toolchain(args, config, records)
    output.mkdir(parents=True, exist_ok=False)

    source, build, prefix = output / "source", output / "build", output / "prefix"
    package = output / "python/pybammsolvers"
    logs, archives = output / "logs", output / ".archives"
    for directory in (source, build, prefix, package.parent, logs, archives):
        directory.mkdir(parents=True, exist_ok=True)
    readme = """# Isolated native observer build\n\nPinned source archives and the approved observer patch are in `source/`;\nCMake build trees are in `build/`; private SuiteSparse/SUNDIALS libraries are\nin `prefix/`; the copied Python package and extension are in `python/`.\n`build_manifest.json` records commands and source/tool/binary/dependency hashes.\nThe run performs one import/property check only; it does not call a solver or\nconstruct a DFN. Nothing is installed into the active `pp` environment.\n"""
    (output / "README.md").write_text(readme, encoding="utf-8")

    export_report_path = output / "export_audit.json"
    version_script_path = output / "native_exports.map"
    export_audit = None
    if symbol_inputs is not None:
        version_script_path.write_bytes(symbol_inputs["version_script"])
        export_audit = {
            "status": "prepared", "policy": SYMBOL_LOCALIZATION_POLICY,
            "audit": {"path": str(symbol_inputs["audit_path"]), "sha256": symbol_inputs["audit_sha256"]},
            "reference_extension": {"path": str(symbol_inputs["reference_extension"]),
                                    "sha256": symbol_inputs["reference_sha256"]},
            "symbols": symbol_inputs["symbols"],
            "version_script": {"path": str(version_script_path), "sha256": _file_sha256(version_script_path)},
            "readelf": {"path": str(tools["readelf"]), "sha256": tools["readelf_sha256"]},
            "reference_readelf": None, "candidate_readelf": None, "static_export_check": None,
            "import": None, "physical_acceptance": False,
        }
        _save_import_report(export_report_path, export_audit)
        reference_readelf = _readelf_dynsyms(tools["readelf"], symbol_inputs["reference_extension"],
                                             logs / "reference-dynsym.log", records)
        reference_symbols = _parse_dynsyms(reference_readelf["output"])
        reference_zero = [symbol["name"] for symbol in reference_symbols
            if symbol["binding"] == "WEAK" and symbol["visibility"] in ("DEFAULT", "PROTECTED")
            and symbol["section"] == "ABS" and int(symbol["value"], 16) == 0]
        export_audit["reference_readelf"] = {key: reference_readelf[key]
                                             for key in ("command", "log", "returncode")}
        export_audit["reference_zero_weak_abs"] = sorted(reference_zero)
        if reference_readelf["returncode"] != 0 or sorted(reference_zero) != sorted(symbol_inputs["symbols"]):
            export_audit["status"] = "reference_export_check_failed"
            _save_import_report(export_report_path, export_audit)
            raise RuntimeError("reference dynsym did not match the 12 audited zero WEAK ABS symbols")
        _save_import_report(export_report_path, export_audit)

    archive_hashes = {
        "pybammsolvers": _archive(roots["pybammsolvers"], SOURCE_COMMITS["pybammsolvers"], "", source, archives, tools["git"], records),
        "sundials": _archive(roots["sundials"], SOURCE_COMMITS["sundials"], "sundials/", source, archives, tools["git"], records),
        "suitesparse": _archive(roots["suitesparse"], SOURCE_COMMITS["suitesparse"], "SuiteSparse/", source, archives, tools["git"], records),
    }
    archives.rmdir()
    _log([str(tools["git"]), "apply", "--unsafe-paths", "--directory", str(source), str(patch)],
         PROJECT_ROOT, logs / "observer-patch.log", records)
    shutil.copytree(source / "src/pybammsolvers", package)

    suite_flags = [
        "-DSUITESPARSE_ENABLE_PROJECTS=suitesparse_config;amd;btf;colamd;klu",
        "-DKLU_USE_CHOLMOD=OFF", "-DSUITESPARSE_USE_FORTRAN=OFF",
        "-DSUITESPARSE_DEMOS=OFF",
        "-DBUILD_SHARED_LIBS=ON", "-DBUILD_STATIC_LIBS=OFF",
    ]
    sun_flags = [
        "-DSUNDIALS_INDEX_SIZE=32", "-DSUNDIALS_PRECISION=DOUBLE",
        "-DBUILD_ARKODE=OFF", "-DBUILD_CVODE=OFF", "-DBUILD_CVODES=OFF",
        "-DBUILD_IDA=OFF", "-DBUILD_IDAS=ON", "-DBUILD_KINSOL=OFF",
        "-DBUILD_SHARED_LIBS=ON", "-DBUILD_STATIC_LIBS=OFF",
        "-DBUILD_FORTRAN_MODULE_INTERFACE=OFF", "-DEXAMPLES_ENABLE_C=OFF",
        "-DEXAMPLES_ENABLE_CXX=OFF", "-DEXAMPLES_INSTALL=OFF",
        "-DSUNDIALS_TEST_ENABLE_UNIT_TESTS=OFF",
        "-DBUILD_BENCHMARKS=OFF", "-DSUNDIALS_ENABLE_EXTERNAL_ADDONS=OFF",
        "-DENABLE_OPENMP=ON", "-DENABLE_KLU=ON", "-DENABLE_LAPACK=ON",
        "-DBLA_VENDOR=Intel10_64lp_seq", "-DBLA_SIZEOF_INTEGER=4",
        f"-DLAPACK_mkl_lapack_LIBRARY:FILEPATH={tools['lapack_probe_library']}",
        f"-DSuiteSparse_ROOT={prefix}", f"-DCMAKE_PREFIX_PATH={prefix}",
        f"-DKLU_INCLUDE_DIR={prefix / 'include/suitesparse'}", f"-DKLU_LIBRARY_DIR={prefix / 'lib'}",
    ]
    module_flags = [
        f"-DPYTHON_EXECUTABLE={sys.executable}",
        f"-Dpybind11_DIR={tools['pybind_dir']}",
        f"-DCMAKE_PREFIX_PATH={prefix}", f"-DSUNDIALS_ROOT={prefix}",
        f"-DSuiteSparse_ROOT={prefix}", f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={package}",
        "-DUSE_PYTHON_CASADI=ON",
    ]
    if symbol_inputs is not None:
        module_flags.append(f"-DCMAKE_MODULE_LINKER_FLAGS=-Wl,--version-script={version_script_path}")
    stages = (
        ("suitesparse", source / "SuiteSparse", build / "suitesparse", suite_flags, True),
        ("sundials", source / "sundials", build / "sundials", sun_flags, True),
        ("pybammsolvers", source, build / "pybammsolvers", module_flags, False),
    )
    build_env = os.environ.copy()
    if symbol_inputs is not None:
        build_env.pop("LD_DEBUG", None)
    old_library_path = build_env.get("LD_LIBRARY_PATH", "")
    build_env["LD_LIBRARY_PATH"] = os.pathsep.join([str(prefix / "lib"), str(tools["casadi_library_dir"])]) + (os.pathsep + old_library_path if old_library_path else "")
    for label, source_dir, build_dir, flags, install in stages:
        configure = _cmake_configure(tools["cmake"], tools["ninja"], source_dir, build_dir, prefix,
                                     tools["cc"], tools["cxx"], flags)
        _log(configure, source_dir.parent, logs / f"{label}-configure.log", records, build_env)
        _log([str(tools["cmake"]), "--build", str(build_dir), "--parallel", "4"],
             source_dir.parent, logs / f"{label}-build.log", records, build_env)
        if install:
            _log([str(tools["cmake"]), "--install", str(build_dir)],
                 source_dir.parent, logs / f"{label}-install.log", records, build_env)

    extensions = sorted(p for p in package.glob("idaklu*") if p.is_file() and p.suffix == ".so")
    if len(extensions) != 1:
        raise RuntimeError(f"expected one Linux idaklu extension, found {len(extensions)}")
    extension = extensions[0]
    if symbol_inputs is not None:
        candidate_readelf = _readelf_dynsyms(tools["readelf"], extension,
                                             logs / "candidate-dynsym.log", records)
        candidate_symbols = _parse_dynsyms(candidate_readelf["output"])
        export_check = _check_localized_exports(symbol_inputs["symbols"], reference_symbols, candidate_symbols)
        if candidate_readelf["returncode"] != 0 or not candidate_symbols:
            export_check["accepted"] = False
            export_check["issues"].append("candidate readelf failed or returned no dynamic symbols")
        export_audit["candidate_readelf"] = {key: candidate_readelf[key]
                                             for key in ("command", "log", "returncode")}
        export_audit["static_export_check"] = export_check
        export_audit["status"] = "static_accepted" if export_check["accepted"] else "static_rejected"
        _save_import_report(export_report_path, export_audit)
        if not export_check["accepted"]:
            raise RuntimeError("candidate dynsym failed static export acceptance; see export_audit.json")

    import_env = build_env.copy()
    old_pythonpath = import_env.get("PYTHONPATH", "")
    import_env["PYTHONPATH"] = str(output / "python") + (os.pathsep + old_pythonpath if old_pythonpath else "")
    import_report_path = None
    if symbol_inputs is not None:
        import_env["PYTHONDONTWRITEBYTECODE"] = "1"
        import_env["LD_DEBUG"] = config["symbol_localization"]["loader_debug"]
        import_code = _import_check_code(package / "__init__.py", extension)
        import_command = [sys.executable, "-B", "-u", "-X", "faulthandler", "-c", import_code]
        check_log = logs / "candidate-import-loader.log"
        import_report_path = output / "import_check.json"
        candidate_import = {"status": "prepared", "command": import_command, "cwd": str(output),
            "python_executable": sys.executable, "log": str(check_log), "returncode": None,
            "loader_debug": config["symbol_localization"]["loader_debug"],
            "environment": {name: import_env[name] for name in (
                "LD_LIBRARY_PATH", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "LD_DEBUG")},
            "standalone_ldd_is_not_runtime_mapping": True, "solver_api_called": False,
            "physical_acceptance": False}
        import_report_path.write_text(json.dumps(candidate_import, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
        records.append({"argv": import_command, "cwd": str(output), "log": str(check_log),
                        "purpose": "one candidate import/version/property check with LD_DEBUG=bindings"})
        with check_log.open("w", encoding="utf-8") as stream:
            result = subprocess.run(import_command, cwd=output, env=import_env, stdout=stream,
                                    stderr=subprocess.STDOUT, text=True, check=False)
            stream.write(f"\nreturncode: {result.returncode}\n")
        candidate_import["returncode"] = result.returncode
        candidate_import["status"] = "import_property_verified" if result.returncode == 0 else "import_failed"
        candidate_import["extension_import_verified"] = result.returncode == 0
        import_report_path.write_text(json.dumps(candidate_import, indent=2, sort_keys=True) + "\n",
                                      encoding="utf-8")
        export_audit["import"] = {key: candidate_import[key] for key in (
            "status", "command", "log", "returncode", "loader_debug",
            "standalone_ldd_is_not_runtime_mapping", "solver_api_called", "physical_acceptance")}
        export_audit["status"] = candidate_import["status"]
        _save_import_report(export_report_path, export_audit)
        if result.returncode:
            raise RuntimeError(f"candidate import/property check failed with returncode={result.returncode}; see {check_log}")
        ldd_env = import_env.copy()
        ldd_env.pop("LD_DEBUG", None)
    else:
        import_code = (
            "import pybammsolvers; "
            "assert pybammsolvers.__version__ == '0.6.0'; "
            "assert hasattr(pybammsolvers.idaklu.solution, 'error_test_snapshot')"
        )
        check_log = logs / "extension-import-property-check.log"
        with check_log.open("w", encoding="utf-8") as stream:
            result = subprocess.run([sys.executable, "-c", import_code], env=import_env,
                                    stdout=stream, stderr=subprocess.STDOUT, text=True, check=False)
            stream.write(f"\nreturncode: {result.returncode}\n")
        records.append({"argv": [sys.executable, "-c", import_code], "cwd": str(output),
                        "log": str(check_log), "purpose": "import/version/property check; no solver call"})
        if result.returncode:
            raise RuntimeError(
                f"extension import/property check failed with returncode={result.returncode}; see {check_log}"
            )
        ldd_env = import_env

    ldd_text = str(_capture([str(tools["ldd"]), str(extension)], records, env=ldd_env))
    dependencies = []
    for line in ldd_text.splitlines():
        match = re.search(r"=>\s+(/\S+)", line)
        if match:
            path = Path(match.group(1))
            if path.is_file():
                dependencies.append({"path": str(path.resolve()), "sha256": _file_sha256(path)})
        elif "not found" in line:
            raise RuntimeError(f"unresolved extension dependency: {line.strip()}")

    manifest_data = {
        "schema_version": 1, "purpose": config["purpose"], "status": "built_and_property_checked",
        "build_authorization": config["build_authorization"], "resource_scope": config["resources"],
        "slurm": job, "source_commits": SOURCE_COMMITS.copy(),
        "source_blob_sha256": verified["source_blob_sha256"], "patch_sha256": verified["patch_sha256"],
        "source_manifest_sha256": verified["source_manifest_sha256"], "source_archive_sha256": archive_hashes,
        "tools": {
            "cmake": {"path": str(tools["cmake"]), "version": config["cmake_version"],
                      "sha256": config["cmake_sha256"]},
            "ninja": {"path": str(tools["ninja"]), "version": tools["ninja_version"],
                      "sha256": tools["ninja_sha256"]},
            "lapack_probe_library": {"path": str(tools["lapack_probe_library"]),
                                     "sha256": tools["lapack_probe_library_sha256"]},
            "pybind11": {"cmake_dir": str(tools["pybind_dir"]), "version": config["pybind11_version"],
                         "tree_sha256": config["pybind11_tree_sha256"]},
            "python": {"path": sys.executable, "version": sys.version.split()[0]},
            "casadi_version": config["build_backend"]["casadi_version"],
            "casadi_library_dir": str(tools["casadi_library_dir"]),
            "compilers": {
                name: {"path": str(tools[name]), "version": tools["compiler_versions"][name],
                       "sha256": _file_sha256(tools[name])}
                for name in ("cc", "cxx")
            },
        },
        "commands": records,
        "environment": {"loaded_modules": job["loaded_modules"],
                        "cc": os.environ.get("CC", "cc"), "cxx": os.environ.get("CXX", "c++"),
                        "LD_LIBRARY_PATH_prefix": str(prefix / "lib")},
        "extension": {"path": str(extension.relative_to(output)), "sha256": _file_sha256(extension)},
        "dependency_libraries": sorted(dependencies, key=lambda row: row["path"]),
        "native_extension_imported": True, "solver_api_called": False,
        "integrations_or_ic_solves": 0, "dfn_builds_or_solves": 0, "training_runs": 0,
        "installed_into_pp": False, "wheel_binary_equivalence_verified": False,
    }
    if symbol_inputs is not None:
        manifest_data["tools"]["readelf"] = {"path": str(tools["readelf"]),
                                               "sha256": tools["readelf_sha256"]}
        manifest_data["symbol_localization"] = {
            "policy": SYMBOL_LOCALIZATION_POLICY,
            "authorization": config["symbol_localization"]["authorization"],
            "audit_path": str(symbol_inputs["audit_path"]), "audit_sha256": symbol_inputs["audit_sha256"],
            "reference_extension": str(symbol_inputs["reference_extension"]),
            "reference_extension_sha256": symbol_inputs["reference_sha256"],
            "symbols": symbol_inputs["symbols"], "version_script": str(version_script_path),
            "version_script_sha256": symbol_inputs["script_sha256"],
            "export_audit": str(export_report_path), "export_audit_sha256": _file_sha256(export_report_path),
            "static_export_check": export_audit["static_export_check"],
            "import_check": str(import_report_path), "import_check_sha256": _file_sha256(import_report_path),
            "loader_log": str(check_log), "loader_log_sha256": _file_sha256(check_log),
            "loader_debug": config["symbol_localization"]["loader_debug"],
            "standalone_ldd_is_not_runtime_mapping": True, "physical_acceptance": False,
        }
    (output / "build_manifest.json").write_text(json.dumps(manifest_data, indent=2, sort_keys=True) + "\n",
                                                 encoding="utf-8")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--import-diagnostic", action="store_true")
    mode.add_argument("--native-backtrace", action="store_true")
    parser.add_argument("--pybammsolvers-root")
    parser.add_argument("--sundials-root")
    parser.add_argument("--suitesparse-root")
    parser.add_argument("--cmake")
    parser.add_argument("--ninja")
    parser.add_argument("--pybind11-dir")
    parser.add_argument("--output-dir", required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    config_path = Path(args.config).expanduser()
    if args.import_diagnostic:
        _main_import_diagnostic(args, _read_config(config_path))
        return 0
    if args.native_backtrace:
        _main_native_backtrace(args, _read_config(config_path))
        return 0
    missing = [name for name in ("pybammsolvers_root", "sundials_root", "suitesparse_root",
                                  "cmake", "ninja", "pybind11_dir") if not getattr(args, name)]
    if missing:
        parser.error("default build mode requires: " + ", ".join("--" + name.replace("_", "-") for name in missing))
    config = _config(config_path)
    _main_build(args, config)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError) as error:
        print(f"native observer source build refused or failed: {error}", file=sys.stderr)
        raise SystemExit(2) from error
