"""Mock-only tests for the isolated native observer build entry point."""

from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
from types import SimpleNamespace

import pytest

from scripts import joule_mj1_native_error_test_build as module


COMMITS = {
    "pybammsolvers": "6134cd973b06498bd54d0399cb41fa84f9d493c9",
    "sundials": "e941546af1a5b5e492dcac0a1872540e9961c556",
    "suitesparse": "d3c4926d2c47fd6ae558e898bfc072ade210a2a1",
}
NINJA_VERSION = "1.11.1.git.kitware.jobserver-1"
ZERO_WEAK_ABS_NAMES = [f"_Zmock_weak_abs_{index:02d}" for index in range(12)]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tree_sha(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file() and "__pycache__" not in p.parts):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _make_contract_tree(tmp_path: Path):
    project = tmp_path / "project"
    assets = project / "src/degradation"
    assets.mkdir(parents=True)
    patch = assets / "joule_mj1_idas_error_test.patch"
    patch.write_text(
        "diff --git a/src/pybammsolvers/idaklu.cpp b/src/pybammsolvers/idaklu.cpp\n"
        "--- a/src/pybammsolvers/idaklu.cpp\n+++ b/src/pybammsolvers/idaklu.cpp\n"
        "diff --git a/sundials/include/idas/idas.h b/sundials/include/idas/idas.h\n"
        "--- a/sundials/include/idas/idas.h\n+++ b/sundials/include/idas/idas.h\n",
        encoding="utf-8",
    )
    source_blobs = {
        f"{repo}:{path}": f"pristine {repo} {path}\n".encode()
        for repo, path in module.PATCHED_SOURCE_BLOBS
    }
    manifest_lines = [
        "# test source manifest",
        f"pybammsolvers_commit={COMMITS['pybammsolvers']}",
        f"pybammsolvers_sundials_submodule_commit={COMMITS['sundials']}",
        *[f"{_sha(data)}  {label}" for label, data in sorted(source_blobs.items())],
        f"{_sha(patch.read_bytes())}  patch:src/degradation/joule_mj1_idas_error_test.patch",
    ]
    source_manifest = assets / "joule_mj1_idas_error_test_sources.sha256"
    source_manifest.write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    cmake = tmp_path / "tools/cmake"
    cmake.parent.mkdir(parents=True)
    cmake.write_bytes(b"fake cmake binary")
    cmake.chmod(0o755)
    ninja = tmp_path / "tools/ninja"
    ninja.write_bytes(b"fake pinned ninja binary")
    ninja.chmod(0o755)
    mkl_library = tmp_path / "tools/mkl/lib/intel64/libmkl_gf_lp64.so"
    mkl_library.parent.mkdir(parents=True)
    mkl_library.write_bytes(b"fake pinned GNU LP64 MKL LAPACK library")
    pybind_dir = tmp_path / "tools/pybind11/share/cmake/pybind11"
    pybind_dir.mkdir(parents=True)
    (pybind_dir / "pybind11Config.cmake").write_text("# fake config\n", encoding="utf-8")
    (pybind_dir / "pybind11ConfigVersion.cmake").write_text(
        'set(PACKAGE_VERSION "3.0.1")\n', encoding="utf-8"
    )
    (pybind_dir.parents[2] / "include/pybind11").mkdir(parents=True)
    (pybind_dir.parents[2] / "include/pybind11/pybind11.h").write_text(
        "// fake header\n", encoding="utf-8"
    )
    (pybind_dir.parents[2] / "__pycache__").mkdir()
    (pybind_dir.parents[2] / "__pycache__/ignored.pyc").write_bytes(b"ignored")

    roots = {}
    for name in COMMITS:
        roots[name] = tmp_path / "sources" / name
        roots[name].mkdir(parents=True)

    config = {
        "purpose": "cell_1_native_error_test_observer_build",
        "method_approved": True,
        "method_authorization": {"source": "session approval", "scope": "method and code"},
        "build_approved": True,
        "build_authorization": {"source": "explicit human approval", "scope": "one isolated native build"},
        "budget_consumed": False,
        "source_commits": COMMITS.copy(),
        "patch": "src/degradation/joule_mj1_idas_error_test.patch",
        "patch_sha256": _sha(patch.read_bytes()),
        "source_manifest": "src/degradation/joule_mj1_idas_error_test_sources.sha256",
        "source_manifest_sha256": _sha(source_manifest.read_bytes()),
        "resources": module.RESOURCES.copy(),
        "build_scope": module.BUILD_SCOPE.copy(),
        "observer": module.OBSERVER.copy(),
        "build_backend": {**module.BUILD_BACKEND, "generator": "Ninja"},
        "cmake_version": "3.27.9",
        "cmake_sha256": _sha(cmake.read_bytes()),
        "ninja_version": NINJA_VERSION,
        "ninja_sha256": _sha(ninja.read_bytes()),
        "lapack_probe_library_sha256": _sha(mkl_library.read_bytes()),
        "pybind11_version": "3.0.1",
        "pybind11_tree_sha256": _tree_sha(pybind_dir.parents[2]),
    }
    config_path = tmp_path / "build_contract.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return (project, config, config_path, patch, source_manifest, source_blobs,
            cmake, ninja, mkl_library, pybind_dir, roots)


def _attach_symbol_localization(project: Path, config: dict, config_path: Path):
    reference = project / "reference/idaklu-reference.so"
    reference.parent.mkdir(parents=True)
    reference.write_bytes(b"mock reference extension")
    script = module._render_local_version_script(ZERO_WEAK_ABS_NAMES)
    audit = project / "results/linkage_audit.json"
    audit.parent.mkdir(parents=True)
    audit_data = {
        "input_files": {"extension": {"path": str(reference.resolve()), "sha256": _sha(reference.read_bytes())}},
        "zero_weak_abs_exports": [
            {"name": name, "value": "0000000000000000", "binding": "WEAK",
             "visibility": "DEFAULT", "section": "ABS"}
            for name in ZERO_WEAK_ABS_NAMES
        ],
        "proposed_candidate_not_authorized": {
            "version_script": script.decode("utf-8"), "version_script_sha256": _sha(script),
        },
    }
    audit.write_text(json.dumps(audit_data, indent=2) + "\n", encoding="utf-8")
    config["symbol_localization"] = {
        "approved": True,
        "authorization": {"source": "mock user approval", "scope": "one candidate build"},
        "policy": "localize_registered_zero_weak_abs_only",
        "audit": "results/linkage_audit.json", "audit_sha256": _sha(audit.read_bytes()),
        "reference_extension": "reference/idaklu-reference.so", "expected_symbol_count": 12,
        "script_sha256": _sha(script), "loader_debug": "bindings",
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return reference, audit, audit_data


def _readelf_fixture(symbols):
    rows = ["Symbol table '.dynsym' contains mock entries:",
            "   Num:    Value          Size Type    Bind   Vis      Ndx Name"]
    for index, symbol in enumerate(symbols):
        rows.append(
            f" {index}: {symbol['value']} {symbol.get('size', 0)} {symbol['type']} "
            f"{symbol['binding']} {symbol['visibility']} {symbol['section']} {symbol['name']}"
        )
    return "\n".join(rows) + "\n"


def _build_args(config_path, output, tmp_path):
    return ["--config", str(config_path), "--output-dir", str(output),
        "--pybammsolvers-root", str(tmp_path / "missing-pybammsolvers"),
        "--sundials-root", str(tmp_path / "missing-sundials"),
        "--suitesparse-root", str(tmp_path / "missing-suitesparse"),
        "--cmake", str(tmp_path / "missing-cmake"), "--ninja", str(tmp_path / "missing-ninja"),
        "--pybind11-dir", str(tmp_path / "missing-pybind")]


def _slurm_environment(monkeypatch, compiler_dir: Path | None = None):
    monkeypatch.setenv("SLURM_JOB_ID", "12345")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "CPUcompute")
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "4")
    monkeypatch.setenv("LOADEDMODULES", "gnu9/9.3.0:mkl/2020.4")
    if compiler_dir is None:
        monkeypatch.setenv("CC", "/tools/gcc")
        monkeypatch.setenv("CXX", "/tools/g++")
        return "/tools/gcc", "/tools/g++"
    compiler_dir.mkdir(parents=True)
    cc, cxx = compiler_dir / "gcc", compiler_dir / "g++"
    cc.write_bytes(b"mock gcc")
    cxx.write_bytes(b"mock g++")
    monkeypatch.setenv("CC", str(cc))
    monkeypatch.setenv("CXX", str(cxx))
    return str(cc), str(cxx)


def _make_import_diagnostic_tree(tmp_path: Path):
    project = tmp_path / "project"
    source_root = project / "results/native_build/39289"
    source_root.mkdir(parents=True)
    original = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_native_error_test.json").read_text())
    diagnostic = original["import_diagnostic"].copy()
    diagnostic.update(approved=True, authorization={"source": "mock approval", "scope": "mock-only"},
                      budget_consumed=False)
    diagnostic["source_build_root"] = "results/native_build/39289"
    audit = source_root / "terminal_audit.json"
    audit.write_text("mock terminal audit\n", encoding="utf-8")
    diagnostic["source_terminal_audit_sha256"] = _sha(audit.read_bytes())
    artifacts = {}
    for relative in diagnostic["artifact_sha256"]:
        path = source_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"mock artifact {relative}\n".encode())
        artifacts[relative] = _sha(path.read_bytes())
    diagnostic["artifact_sha256"] = artifacts
    config = {
        "build_approved": False,
        "budget_consumed": original["budget_consumed"],
        "import_diagnostic": diagnostic,
    }
    config_path = tmp_path / "import_diagnostic.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return project, source_root, audit, config, config_path


def _diag_environment(monkeypatch, tmp_path: Path, *, ldd_returncode=0, import_returncode=0, ldd_output=None):
    _slurm_environment(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "39290")
    project, source_root, audit, config, config_path = _make_import_diagnostic_tree(tmp_path)
    monkeypatch.setattr(module, "PROJECT_ROOT", project)
    monkeypatch.setattr(module, "sys", SimpleNamespace(
        executable=sys.executable, version_info=SimpleNamespace(major=3, minor=11), version="3.11.mock",
    ))
    casadi_dir = tmp_path / "casadi"
    casadi_dir.mkdir()
    dependency = tmp_path / "lib/libmkl_rt.so"
    dependency.parent.mkdir()
    dependency.write_bytes(b"mock dependency")
    monkeypatch.setattr(module.metadata, "version", lambda name: "3.7.2")
    monkeypatch.setattr(module.metadata, "distribution",
        lambda name: SimpleNamespace(locate_file=lambda path: casadi_dir))
    monkeypatch.setattr(module.shutil, "which", lambda name: "/usr/bin/ldd" if name == "ldd" else None)
    extension = next(source_root.glob("python/pybammsolvers/idaklu*.so"))
    output_text = ldd_output or f"\tlibmkl_rt.so => {dependency} (0x0)\n"
    calls = []
    import_calls = 0

    def fake_run(command, *, cwd=None, env=None, capture_output=False, text=False, stdout=None, stderr=None, check=False):
        nonlocal import_calls
        command = [str(item) for item in command]
        calls.append(command)
        if command == ["/usr/bin/ldd", str(extension.resolve())]:
            return SimpleNamespace(returncode=ldd_returncode, stdout=output_text, stderr="")
        if command and command[0] == sys.executable and "-c" in command:
            import_calls += 1
            if import_returncode == 0:
                stdout.write("before_import\nafter_import\nafter_version\nafter_property\n")
            return SimpleNamespace(returncode=import_returncode, stdout="", stderr="")
        raise AssertionError(f"unexpected diagnostic subprocess: {command}")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    return project, source_root, audit, config, config_path, output_text, dependency, calls, lambda: import_calls


def _import_diag_args(config_path: Path, output: Path):
    return ["--config", str(config_path), "--output-dir", str(output), "--import-diagnostic"]


def _all_tree_sha(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _make_native_backtrace_tree(tmp_path: Path):
    project, source_root, audit, config, _ = _make_import_diagnostic_tree(tmp_path)
    package_file = source_root / "python/pybammsolvers/__init__.py"
    extension = next(source_root.glob("python/pybammsolvers/idaklu*.so"))
    code = module._import_check_code(package_file, extension.resolve())
    python = sys.executable
    dependencies = []
    for index in range(27):
        dependency = tmp_path / f"dependencies/lib{index}.so"
        dependency.parent.mkdir(parents=True, exist_ok=True)
        dependency.write_bytes(f"mock dependency {index}\n".encode())
        dependencies.append({"path": str(dependency.resolve()), "sha256": _sha(dependency.read_bytes())})
    source_report = {
        "status": "import_failed", "slurm": {"job_id": "39295"},
        "source_build_root": str(source_root.resolve()),
        "source_terminal_audit": {"path": str(audit.resolve()), "sha256": config["import_diagnostic"]["source_terminal_audit_sha256"]},
        "artifact_sha256": config["import_diagnostic"]["artifact_sha256"],
        "python": {"executable": python, "version": "3.11.15"},
        "environment": {"LD_LIBRARY_PATH": "/private/prefix/lib:/casadi/lib:/module/lib",
                        "PYTHONPATH": str(source_root / "python") + ":src:.",
                        "PYTHONDONTWRITEBYTECODE": "1"},
        "ldd": {"returncode": 0, "unresolved": [], "dependencies": dependencies},
        "import": {"command": [python, "-B", "-u", "-X", "faulthandler", "-c", code], "returncode": -11},
        "extension_import_verified": False,
    }
    report_relative = Path("results/native_build/39295/import_diagnostic.json")
    report_path = project / report_relative
    report_path.parent.mkdir(parents=True)
    report_path.write_text(json.dumps(source_report, indent=2) + "\n", encoding="utf-8")

    gdb_root = project / "scratch/native_error_test_tools/gdb"
    gdb_binary = gdb_root / "bin/gdb"
    gdb_binary.parent.mkdir(parents=True)
    gdb_binary.write_bytes(b"mock pinned gdb")
    gdb_binary.chmod(0o755)
    for relative in ("share/gdb/version.dat", "share/guile/2.0/init.scm", "lib/guile/2.0/ccache/init.go"):
        path = gdb_root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"{relative}\n".encode())
    lib_target = gdb_root / "lib/libgdbsupport.so.1"
    lib_target.parent.mkdir(parents=True, exist_ok=True)
    lib_target.write_bytes(b"gdb shared lib")
    (gdb_root / "lib/libgdbsupport.so").symlink_to(lib_target.name)

    native = config.get("native_backtrace", {})
    original = json.loads((module.PROJECT_ROOT / "configs/joule_mj1_7d_native_error_test.json").read_text())
    native = original["native_backtrace"].copy()
    native.update(approved=True, authorization={"source": "mock approval", "scope": "mock-only"},
                  budget_consumed=False)
    native["source_diagnostic_report"] = report_relative.as_posix()
    native["source_diagnostic_report_sha256"] = _sha(report_path.read_bytes())
    native["gdb_root"] = "scratch/native_error_test_tools/gdb"
    native["gdb_tree_sha256"] = _all_tree_sha(gdb_root)
    native["gdb_binary_sha256"] = _sha(gdb_binary.read_bytes())
    config["native_backtrace"] = native
    config_path = tmp_path / "native_backtrace.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    return project, source_root, report_path, gdb_root, gdb_binary, config, config_path


def _native_environment(monkeypatch, tmp_path: Path, *, gdb_returncode=0, gdb_output=None):
    _slurm_environment(monkeypatch)
    monkeypatch.setenv("SLURM_JOB_ID", "39300")
    project, source_root, report_path, gdb_root, gdb_binary, config, config_path = _make_native_backtrace_tree(tmp_path)
    monkeypatch.setattr(module, "PROJECT_ROOT", project)
    monkeypatch.setattr(module, "sys", SimpleNamespace(
        executable=sys.executable, version_info=SimpleNamespace(major=3, minor=11, micro=15), version="3.11.15 mock",
    ))
    output_text = gdb_output if gdb_output is not None else (
        "Program received signal SIGSEGV, Segmentation fault.\n"
        "NATIVE_BACKTRACE_BEGIN\nThread 1 (Thread 0x1):\n#0  0x1234 in crash ()\n"
        "NATIVE_BACKTRACE_END\n"
    )
    calls = []

    def fake_run(command, *, cwd=None, env=None, capture_output=False, text=False, stdout=None, stderr=None, check=False):
        command = [str(item) for item in command]
        calls.append((command, Path(cwd) if cwd else None, env))
        if command[0] != str(gdb_binary):
            raise AssertionError(f"unexpected native diagnostic subprocess: {command}")
        stdout.write(output_text)
        return SimpleNamespace(returncode=gdb_returncode, stdout="", stderr="")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    return project, source_root, report_path, gdb_root, gdb_binary, config, config_path, calls


def _native_args(config_path: Path, output: Path):
    return ["--config", str(config_path), "--output-dir", str(output), "--native-backtrace"]


@pytest.mark.parametrize(("field", "value", "message"), [
    ("approved", False, "approved"), ("budget_consumed", True, "budget_consumed"),
])
def test_native_backtrace_rejects_unapproved_or_consumed_before_source_output_or_subprocess(
    tmp_path, monkeypatch, field, value, message
):
    project, _, _, _, _, config, config_path = _make_native_backtrace_tree(tmp_path)
    config["native_backtrace"][field] = value
    config["native_backtrace"]["source_diagnostic_report"] = "missing/report.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(module, "PROJECT_ROOT", project)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("subprocess before native approval"))
    output = tmp_path / "refused"
    with pytest.raises(ValueError, match=message):
        module.main(_native_args(config_path, output))
    assert not output.exists()


def test_native_backtrace_rejects_source_or_gdb_hash_drift(tmp_path, monkeypatch):
    project, source, report_path, gdb_root, _, _, config_path, _ = _native_environment(monkeypatch, tmp_path)
    drift = source / "python/pybammsolvers/version.py"
    drift.write_text("changed\n", encoding="utf-8")
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("subprocess before source hash check"))
    with pytest.raises(ValueError, match="artifact SHA"):
        module.main(_native_args(config_path, tmp_path / "source-drift"))
    drift.write_text("mock artifact python/pybammsolvers/version.py\n", encoding="utf-8")
    original_report = report_path.read_bytes()
    report_path.write_bytes(original_report + b"drift\n")
    with pytest.raises(ValueError, match="source diagnostic report SHA"):
        module.main(_native_args(config_path, tmp_path / "report-drift"))
    report_path.write_bytes(original_report)
    gdb_file = gdb_root / "share/gdb/version.dat"
    gdb_file.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="GDB tree SHA"):
        module.main(_native_args(config_path, tmp_path / "gdb-drift"))


def test_native_backtrace_success_is_one_run_with_isolated_environments(tmp_path, monkeypatch):
    _, source, _, gdb_root, gdb_binary, _, config_path, calls = _native_environment(monkeypatch, tmp_path)
    output = tmp_path / "captured"
    assert module.main(_native_args(config_path, output)) == 0
    report = json.loads((output / "native_backtrace.json").read_text(encoding="utf-8"))
    assert report["status"] == "backtrace_captured"
    assert report["gdb_returncode"] == 0
    assert report["inferior_signal"] == "SIGSEGV"
    assert report["extension_import_verified"] is False
    assert report["physical_acceptance"] is False
    assert report["gdb_environment"]["PYTHONDONTWRITEBYTECODE"] == "1"
    source_command = report["source_import_command"]
    code_bytes = source_command[-1].encode("utf-8")
    script = Path(report["import_check_script"]["path"])
    assert script.read_bytes() == code_bytes
    assert report["import_check_script"]["sha256"] == _sha(code_bytes)
    assert report["inferior_command"] == source_command[:-2] + [str(script)]
    assert len(calls) == 1
    command, cwd, env = calls[0]
    assert cwd == output
    assert command[:4] == [str(gdb_binary), "--nx", "--nh", "--batch"]
    assert f"--data-directory={gdb_root / 'share/gdb'}" in command
    inferior_argv = command[command.index("--args") + 1:]
    assert inferior_argv == report["inferior_command"]
    assert all(not any(character.isspace() for character in argument) for argument in inferior_argv)
    assert env["LD_LIBRARY_PATH"] == str(gdb_root / "lib")
    assert env["GUILE_LOAD_PATH"] == str(gdb_root / "share/guile/2.0")
    assert env["GUILE_LOAD_COMPILED_PATH"] == str(gdb_root / "lib/guile/2.0/ccache")
    assert env["GUILE_AUTO_COMPILE"] == "0"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"
    assert "PYTHONPATH" not in env
    gdb_commands = (output / "commands.gdb").read_text(encoding="utf-8").splitlines()
    assert gdb_commands.count("run") == 1
    assert not any(line.strip().startswith(("continue", "attach")) for line in gdb_commands)
    assert "thread apply all bt 32" in gdb_commands
    assert f"set environment LD_LIBRARY_PATH {report['inferior_environment']['LD_LIBRARY_PATH']}" in gdb_commands
    assert "unset environment GUILE_LOAD_PATH" in gdb_commands
    assert "unset environment GUILE_LOAD_COMPILED_PATH" in gdb_commands
    assert "unset environment GUILE_AUTO_COMPILE" in gdb_commands
    assert report["inferior_environment"]["PYTHONPATH"].startswith(str(source / "python"))
    assert report["inferior_environment"]["LD_LIBRARY_PATH"] != env["LD_LIBRARY_PATH"]
    assert "NATIVE_BACKTRACE_BEGIN" in (output / "native_backtrace.log").read_text(encoding="utf-8")
    assert not (output / "build_manifest.json").exists()


def test_native_backtrace_preserves_gdb_failure_report(tmp_path, monkeypatch):
    *_, config_path, calls = _native_environment(
        monkeypatch, tmp_path, gdb_returncode=1, gdb_output="ptrace: operation not permitted\n"
    )
    output = tmp_path / "gdb-failed"
    with pytest.raises(RuntimeError, match="GDB.*returncode=1"):
        module.main(_native_args(config_path, output))
    report = json.loads((output / "native_backtrace.json").read_text(encoding="utf-8"))
    assert report["status"] == "gdb_failed"
    assert report["gdb_returncode"] == 1
    assert report["inferior_signal"] is None
    assert len(calls) == 1
    assert "operation not permitted" in (output / "native_backtrace.log").read_text(encoding="utf-8")


def test_native_backtrace_nonzero_gdb_with_stack_is_not_captured_success(tmp_path, monkeypatch):
    stack = (
        "Program received signal SIGSEGV, Segmentation fault.\n"
        "NATIVE_BACKTRACE_BEGIN\nThread 1:\n#0  0x1234 in crash ()\nNATIVE_BACKTRACE_END\n"
    )
    *_, config_path, calls = _native_environment(
        monkeypatch, tmp_path, gdb_returncode=1, gdb_output=stack
    )
    output = tmp_path / "gdb-stack-nonzero"
    with pytest.raises(RuntimeError, match="returncode=1"):
        module.main(_native_args(config_path, output))
    report = json.loads((output / "native_backtrace.json").read_text(encoding="utf-8"))
    assert report["status"] == "gdb_failed"
    assert report["gdb_returncode"] == 1
    assert report["inferior_signal"] == "SIGSEGV"
    assert report["stack_frame_detected"] is True
    assert "NATIVE_BACKTRACE_BEGIN" in (output / "native_backtrace.log").read_text(encoding="utf-8")
    assert len(calls) == 1


def test_native_backtrace_refuses_existing_output(tmp_path, monkeypatch):
    *_, config_path, calls = _native_environment(monkeypatch, tmp_path)
    output = tmp_path / "existing-native"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists"):
        module.main(_native_args(config_path, output))
    assert calls == []
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_import_and_native_modes_are_mutually_exclusive(tmp_path):
    with pytest.raises(SystemExit):
        module.main(["--config", "unused", "--output-dir", "unused", "--import-diagnostic", "--native-backtrace"])


@pytest.mark.parametrize(("failure", "message"), [
    ("approval", "approval"), ("audit_sha", "audit SHA"),
    ("script_sha", "version script"), ("unsafe_name", "12 unique zero WEAK ABS"),
])
def test_symbol_localization_contract_and_audit_are_bounded_before_source_commands(
    tmp_path, monkeypatch, failure, message
):
    project, config, config_path, *_ = _make_contract_tree(tmp_path)
    _, audit_path, audit_data = _attach_symbol_localization(project, config, config_path)
    if failure == "approval":
        config["symbol_localization"]["approved"] = False
    elif failure == "audit_sha":
        config["symbol_localization"]["audit_sha256"] = "0" * 64
    elif failure == "script_sha":
        config["symbol_localization"]["script_sha256"] = "0" * 64
    else:
        audit_data["zero_weak_abs_exports"][0]["name"] = "global:*"
        audit_path.write_text(json.dumps(audit_data, indent=2) + "\n", encoding="utf-8")
        config["symbol_localization"]["audit_sha256"] = _sha(audit_path.read_bytes())
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(module, "PROJECT_ROOT", project)
    _slurm_environment(monkeypatch)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("source command before symbol preflight"))
    output = tmp_path / "refused-symbol-candidate"
    with pytest.raises(ValueError, match=message):
        module.main(_build_args(config_path, output, tmp_path))
    assert not output.exists()


@pytest.mark.parametrize(("field", "value", "message"), [
    ("approved", False, "approved"), ("budget_consumed", True, "budget_consumed"),
])
def test_import_diagnostic_rejects_unapproved_or_consumed_before_input_output_or_subprocess(
    tmp_path, monkeypatch, field, value, message
):
    project, source_root, _, config, config_path = _make_import_diagnostic_tree(tmp_path)
    config["import_diagnostic"][field] = value
    config["import_diagnostic"]["source_build_root"] = "missing/source/must/not/be/read"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setattr(module, "PROJECT_ROOT", project)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("subprocess before diagnostic approval"))
    output = tmp_path / "not-created"
    with pytest.raises(ValueError, match=message):
        module.main(_import_diag_args(config_path, output))
    assert source_root.exists()
    assert not output.exists()


def test_import_diagnostic_rejects_artifact_sha_drift_before_ldd(tmp_path, monkeypatch):
    project, source_root, _, config, config_path, *_ = _diag_environment(monkeypatch, tmp_path)
    drifted = next(source_root.glob("python/pybammsolvers/*.py"))
    drifted.write_text("drifted\n", encoding="utf-8")
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("ldd before artifact SHA validation"))
    output = tmp_path / "no-output"
    with pytest.raises(ValueError, match="artifact SHA"):
        module.main(_import_diag_args(config_path, output))
    assert not output.exists()


def test_import_diagnostic_stops_after_ldd_failure(tmp_path, monkeypatch):
    _, _, _, _, config_path, _, _, calls, import_count = _diag_environment(
        monkeypatch, tmp_path, ldd_returncode=1, ldd_output="libbroken.so => not found\n"
    )
    output = tmp_path / "ldd-failed"
    with pytest.raises(RuntimeError, match="ldd.*returncode=1"):
        module.main(_import_diag_args(config_path, output))
    report = json.loads((output / "import_diagnostic.json").read_text(encoding="utf-8"))
    assert report["ldd"]["returncode"] == 1
    assert report["extension_import_verified"] is False
    assert (output / "ldd.log").read_text(encoding="utf-8").find("not found") >= 0
    assert len(calls) == 1
    assert import_count() == 0


def test_import_diagnostic_preserves_negative_returncode_and_empty_import_output(tmp_path, monkeypatch):
    _, _, _, _, config_path, _, _, calls, import_count = _diag_environment(
        monkeypatch, tmp_path, import_returncode=-11
    )
    output = tmp_path / "import-failed"
    with pytest.raises(RuntimeError, match="returncode=-11"):
        module.main(_import_diag_args(config_path, output))
    report = json.loads((output / "import_diagnostic.json").read_text(encoding="utf-8"))
    assert report["import"]["returncode"] == -11
    assert report["extension_import_verified"] is False
    assert (output / "import.log").read_text(encoding="utf-8").strip() == "returncode: -11"
    assert import_count() == 1
    assert len(calls) == 2
    assert not (output / "build_manifest.json").exists()


def test_import_diagnostic_success_uses_only_ldd_and_one_import(tmp_path, monkeypatch):
    _, source_root, _, _, config_path, _, dependency, calls, import_count = _diag_environment(monkeypatch, tmp_path)
    output = tmp_path / "import-succeeded"
    assert module.main(_import_diag_args(config_path, output)) == 0
    report = json.loads((output / "import_diagnostic.json").read_text(encoding="utf-8"))
    assert report["status"] == "import_property_verified"
    assert report["extension_import_verified"] is True
    assert report["import"]["returncode"] == 0
    assert "PYTHONDONTWRITEBYTECODE" in report["environment"]
    assert report["environment"]["PYTHONPATH"].split(os.pathsep)[0] == str(source_root / "python")
    library_path = report["environment"]["LD_LIBRARY_PATH"].split(os.pathsep)
    assert library_path[:2] == [str(source_root / "prefix/lib"), report["casadi"]["library_dir"]]
    assert report["ldd"]["dependencies"] == [{
        "path": str(dependency.resolve()), "sha256": _sha(dependency.read_bytes()),
    }]
    assert calls[0][0] == "/usr/bin/ldd"
    assert calls[1][0] == sys.executable
    assert "-u" in calls[1] and "-X" in calls[1] and "faulthandler" in calls[1]
    assert len(calls) == 2
    assert all("cmake" not in command[0] for command in calls)
    import_code = calls[1][calls[1].index("-c") + 1]
    assert str(source_root / "python/pybammsolvers/__init__.py") in import_code
    assert str(next(source_root.glob("python/pybammsolvers/idaklu*.so")).resolve()) in import_code
    assert all(marker in (output / "import.log").read_text(encoding="utf-8")
               for marker in ("before_import", "after_import", "after_version", "after_property"))
    assert import_count() == 1
    assert not (output / "build_manifest.json").exists()


def test_import_diagnostic_refuses_existing_output(tmp_path, monkeypatch):
    _, _, _, _, config_path, _, _, calls, _ = _diag_environment(monkeypatch, tmp_path)
    output = tmp_path / "existing-diagnostic"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(ValueError, match="already exists"):
        module.main(_import_diag_args(config_path, output))
    assert calls == []
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_unapproved_contract_stops_before_source_tools_or_output(tmp_path, monkeypatch):
    contract = {
        "build_approved": False,
        "build_authorization": None,
        "budget_consumed": False,
    }
    config = tmp_path / "unapproved.json"
    config.write_text(json.dumps(contract), encoding="utf-8")
    output = tmp_path / "should_not_exist"
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("subprocess before approval"))

    with pytest.raises(ValueError, match="build_approved"):
        module.main([
            "--config", str(config),
            "--pybammsolvers-root", str(tmp_path / "missing-parent"),
            "--sundials-root", str(tmp_path / "missing-sundials"),
            "--suitesparse-root", str(tmp_path / "missing-suite"),
            "--cmake", str(tmp_path / "missing-cmake"),
            "--ninja", str(tmp_path / "missing-ninja"),
            "--pybind11-dir", str(tmp_path / "missing-pybind"),
            "--output-dir", str(output),
        ])
    assert not output.exists()


@pytest.mark.parametrize(("import_returncode", "localize_symbols", "candidate_variant"), [
    (0, False, "valid"), (-11, False, "valid"),
    (0, True, "valid"), (-11, True, "valid"), (0, True, "drift"),
])
def test_approved_build_is_pinned_bounded_and_does_not_install_or_solve(
    tmp_path, monkeypatch, import_returncode, localize_symbols, candidate_variant
):
    project, config, config_path, patch, source_manifest, blobs, cmake, ninja, mkl_library, pybind_dir, roots = _make_contract_tree(tmp_path)
    monkeypatch.setattr(module, "PROJECT_ROOT", project)
    if localize_symbols:
        reference, _, _ = _attach_symbol_localization(project, config, config_path)
        readelf_tool = tmp_path / "tools/readelf"
        readelf_tool.write_bytes(b"mock readelf tool")
        readelf_tool.chmod(0o755)
        reference_symbols = [
            {"value": "0000000000000000", "size": 32, "type": "FUNC", "binding": "WEAK",
             "visibility": "DEFAULT", "section": "ABS", "name": name}
            for name in ZERO_WEAK_ABS_NAMES
        ] + [
            {"value": "0000000000012345", "size": 80, "type": "FUNC", "binding": "GLOBAL",
             "visibility": "DEFAULT", "section": "12", "name": "PyInit_idaklu"},
            {"value": "0000000000014321", "size": 20, "type": "FUNC", "binding": "GLOBAL",
             "visibility": "DEFAULT", "section": "12", "name": "keep_export"},
        ]
        candidate_symbols = [
            {"value": "0000000000001234", "size": 32, "type": "FUNC", "binding": "LOCAL",
             "visibility": "DEFAULT", "section": "12", "name": name}
            for name in ZERO_WEAK_ABS_NAMES
        ] + reference_symbols[-2:]
        if candidate_variant == "drift":
            candidate_symbols.append({"value": "0000000000015555", "size": 12, "type": "FUNC",
                "binding": "GLOBAL", "visibility": "DEFAULT", "section": "12", "name": "new_public_export"})
        reference_dynsyms = _readelf_fixture(reference_symbols)
        candidate_dynsyms = _readelf_fixture(candidate_symbols)
    else:
        reference = None
        readelf_tool = None
        reference_dynsyms = candidate_dynsyms = ""
    cc, cxx = _slurm_environment(monkeypatch, tmp_path / "fake_compilers")
    monkeypatch.setenv("MKLROOT", str(mkl_library.parents[2]))
    monkeypatch.setattr(module.metadata, "version", lambda package: "3.7.2" if package == "casadi" else "0")
    monkeypatch.setattr(module, "sys", SimpleNamespace(
        version_info=SimpleNamespace(major=3, minor=11), executable=sys.executable,
        version="3.11.mock",
    ))
    tool_lookups = []
    def fake_which(name):
        tool_lookups.append(name)
        return {"git": "/usr/bin/git", "patch": None, "make": None, "ninja": None, "ldd": "/usr/bin/ldd",
                "readelf": str(readelf_tool) if readelf_tool else None,
                cc: cc, cxx: cxx}.get(name, name)
    monkeypatch.setattr(module.shutil, "which", fake_which)

    casadi_dir = tmp_path / "casadi"
    casadi_dir.mkdir()
    monkeypatch.setattr(module.metadata, "distribution",
        lambda name: SimpleNamespace(locate_file=lambda path: casadi_dir))

    calls = []
    output = tmp_path / "build-output"
    library = tmp_path / "lib/libmkl_rt.so"
    library.parent.mkdir()
    library.write_bytes(b"mock dependency")
    extension_dir = None
    import_calls = 0
    readelf_calls = []
    import_envs = []
    ldd_envs = []

    def fake_run(command, *, cwd=None, text=False, capture_output=False, stdout=None, stderr=None, check=False, env=None):
        nonlocal extension_dir, import_calls
        command = [str(item) for item in command]
        calls.append((command, Path(cwd) if cwd else None))
        if command and Path(command[0]) == cmake and ("-S" in command or "--build" in command):
            assert env["LD_LIBRARY_PATH"].split(os.pathsep)[0] == str(output / "prefix/lib")
            assert str(casadi_dir) in env["LD_LIBRARY_PATH"].split(os.pathsep)
            assert "LD_DEBUG" not in env
        if localize_symbols and command and Path(command[0]) == readelf_tool:
            readelf_calls.append(command)
            return SimpleNamespace(returncode=0,
                stdout=reference_dynsyms if Path(command[-1]).resolve() == reference.resolve()
                else candidate_dynsyms, stderr="")
        if len(command) >= 5 and command[:2] == ["/usr/bin/git", "-C"] and command[-2:] == ["rev-parse", "HEAD"]:
            root_name = next(name for name, root in roots.items() if str(root) == command[2])
            return SimpleNamespace(returncode=0, stdout=COMMITS[root_name] + "\n", stderr="")
        if command[:2] == ["/usr/bin/git", "-C"] and "show" in command:
            label = next(name for name, root in roots.items() if str(root) == command[2])
            path = command[-1].split(":", 1)[1]
            data = blobs[f"{label}:{path}"]
            return SimpleNamespace(returncode=0, stdout=data, stderr=b"")
        if "archive" in command:
            root_path = Path(command[command.index("-C") + 1])
            name = next(key for key, value in roots.items() if value == root_path)
            prefix_arg = next((arg for arg in command if arg.startswith("--prefix=")), "")
            prefix = prefix_arg.split("=", 1)[1] if prefix_arg else ""
            files = {
                "pybammsolvers": {
                    "CMakeLists.txt": b"# mock parent cmake\n",
                    "src/pybammsolvers/__init__.py": b"__version__ = '0.6.0'\n",
                    "src/pybammsolvers/version.py": b"__version__ = '0.6.0'\n",
                },
                "sundials": {"CMakeLists.txt": b"# mock sundials cmake\n"},
                "suitesparse": {"CMakeLists.txt": b"# mock suitesparse cmake\n"},
            }[name]
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w") as archive:
                for relative, data in files.items():
                    item = tarfile.TarInfo(prefix + relative)
                    item.size = len(data)
                    archive.addfile(item, io.BytesIO(data))
            stdout.write(buffer.getvalue())
            return SimpleNamespace(returncode=0, stdout=None, stderr=b"")
        if command == [str(cmake), "--version"]:
            return SimpleNamespace(returncode=0, stdout="cmake version 3.27.9\n", stderr="")
        if command == [str(ninja), "--version"]:
            return SimpleNamespace(returncode=0, stdout=NINJA_VERSION + "\n", stderr="")
        if command[-1:] == ["--version"] and command[0] in (cc, cxx):
            return SimpleNamespace(returncode=0, stdout=f"{command[0]} 9.3.0\n", stderr="")
        if command and Path(command[0]) == cmake and "-S" in command:
            output_arg = next((value for value in command if value.startswith("-DCMAKE_LIBRARY_OUTPUT_DIRECTORY=")), None)
            if output_arg is not None:
                extension_dir = Path(output_arg.split("=", 1)[1])
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if command and Path(command[0]) == cmake and "--build" in command:
            if Path(command[2]).name == "pybammsolvers":
                extension_dir.mkdir(parents=True, exist_ok=True)
                (extension_dir / "idaklu.cpython-test.so").write_bytes(b"mock extension")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if command and command[0] == "/usr/bin/ldd":
            ldd_envs.append(env)
            return SimpleNamespace(returncode=0, stdout=f"libmkl_rt.so => {library} (0x0)\n", stderr="")
        if command and command[0] == sys.executable and "-c" in command:
            import_calls += 1
            import_envs.append(env)
            return SimpleNamespace(returncode=import_returncode, stdout="", stderr="")
        if stdout is not None:
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(f"unexpected subprocess command: {command}")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    argv = [
        "--config", str(config_path),
        "--pybammsolvers-root", str(roots["pybammsolvers"]),
        "--sundials-root", str(roots["sundials"]),
        "--suitesparse-root", str(roots["suitesparse"]),
        "--cmake", str(cmake),
        "--ninja", str(ninja),
        "--pybind11-dir", str(pybind_dir),
        "--output-dir", str(output),
    ]

    if localize_symbols and candidate_variant == "drift":
        with pytest.raises(RuntimeError, match="static export acceptance"):
            module.main(argv)
        audit_report = json.loads((output / "export_audit.json").read_text(encoding="utf-8"))
        assert audit_report["status"] == "static_rejected"
        assert audit_report["static_export_check"]["accepted"] is False
        assert "non-target public defined export set changed" in audit_report["static_export_check"]["issues"]
        assert import_calls == 0
        assert len(readelf_calls) == 2
        assert (output / "logs/reference-dynsym.log").exists()
        assert (output / "logs/candidate-dynsym.log").exists()
        assert not (output / "build_manifest.json").exists()
        return

    if import_returncode:
        with pytest.raises(RuntimeError, match=f"returncode={import_returncode}") as caught:
            module.main(argv)
        check_log = (output / "logs/candidate-import-loader.log" if localize_symbols
                     else output / "logs/extension-import-property-check.log")
        assert f"returncode: {import_returncode}" in check_log.read_text(encoding="utf-8")
        assert f"returncode={import_returncode}" in str(caught.value)
        assert import_calls == 1
        if localize_symbols:
            import_record = json.loads((output / "import_check.json").read_text(encoding="utf-8"))
            export_record = json.loads((output / "export_audit.json").read_text(encoding="utf-8"))
            assert import_record["returncode"] == import_returncode
            assert import_record["loader_debug"] == "bindings"
            assert import_envs[0]["LD_DEBUG"] == "bindings"
            assert export_record["status"] == "import_failed"
            assert ldd_envs == []
        assert not (output / "build_manifest.json").exists()
        return

    result = module.main(argv)

    assert result == 0
    assert import_calls == 1
    assert (output / "README.md").exists()
    assert (output / "python/pybammsolvers/__init__.py").exists()
    assert (output / "python/pybammsolvers/idaklu.cpython-test.so").exists()
    manifest = json.loads((output / "build_manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "built_and_property_checked"
    assert manifest["source_commits"] == COMMITS
    assert manifest["native_extension_imported"] is True
    assert manifest["solver_api_called"] is False
    assert manifest["tools"]["ninja"] == {
        "path": str(ninja.resolve()), "version": NINJA_VERSION,
        "sha256": _sha(ninja.read_bytes()),
    }
    assert manifest["tools"]["lapack_probe_library"] == {
        "path": str(mkl_library.resolve()), "sha256": _sha(mkl_library.read_bytes()),
    }
    if localize_symbols:
        localization = manifest["symbol_localization"]
        assert localization["policy"] == "localize_registered_zero_weak_abs_only"
        assert localization["symbols"] == ZERO_WEAK_ABS_NAMES
        assert localization["physical_acceptance"] is False
        assert localization["loader_debug"] == "bindings"
        assert localization["static_export_check"]["candidate_public_zero_weak_abs"] == []
        assert localization["static_export_check"]["candidate_pyinit_idaklu_preserved"] is True
        assert manifest["tools"]["readelf"]["path"] == str(readelf_tool.resolve())
        assert len(readelf_calls) == 2
        assert import_envs[0]["LD_DEBUG"] == "bindings"
        assert ldd_envs and "LD_DEBUG" not in ldd_envs[0]
        assert (output / "import_check.json").exists()
        assert (output / "logs/candidate-import-loader.log").exists()
        import_record = json.loads((output / "import_check.json").read_text(encoding="utf-8"))
        assert import_record["cwd"] == str(output)
        assert import_record["python_executable"] == sys.executable
        assert import_record["environment"]["LD_LIBRARY_PATH"].split(os.pathsep)[:2] == [
            str(output / "prefix/lib"), str(casadi_dir),
        ]
        assert import_record["environment"]["PYTHONPATH"].split(os.pathsep)[0] == str(output / "python")
        assert import_record["environment"]["PYTHONDONTWRITEBYTECODE"] == "1"
        assert import_record["environment"]["LD_DEBUG"] == "bindings"
        script_bytes = (output / "native_exports.map").read_bytes()
        assert _sha(script_bytes) == config["symbol_localization"]["script_sha256"]
        assert script_bytes == b"{\n  local:\n" + b"".join(
            f"    {name};\n".encode() for name in ZERO_WEAK_ABS_NAMES
        ) + b"};\n"
    cmake_commands = [command for command, _ in calls if command and Path(command[0]) == cmake and "-S" in command]
    assert len(cmake_commands) == 3
    for command in cmake_commands:
        assert command[command.index("-G") + 1] == "Ninja"
        assert f"-DCMAKE_MAKE_PROGRAM={ninja.resolve()}" in command
    if localize_symbols:
        linker_configures = [command for command in cmake_commands
                             if any(argument.startswith("-DCMAKE_MODULE_LINKER_FLAGS=") for argument in command)]
        assert len(linker_configures) == 1
        assert str(output / "source/sundials") not in linker_configures[0]
        assert str(output / "source/SuiteSparse") not in linker_configures[0]
        assert f"-DCMAKE_MODULE_LINKER_FLAGS=-Wl,--version-script={output / 'native_exports.map'}" in linker_configures[0]
    else:
        assert not any(argument.startswith("-DCMAKE_MODULE_LINKER_FLAGS=")
                       for command in cmake_commands for argument in command)
    assert all(
        command[-2:] == ["--parallel", "4"]
        for command, _ in calls
        if command and Path(command[0]) == cmake and "--build" in command
    )
    sundials = next(command for command in cmake_commands if str(output / "source/sundials") in command)
    lapack_hint = f"-DLAPACK_mkl_lapack_LIBRARY:FILEPATH={mkl_library.resolve()}"
    assert lapack_hint in sundials
    assert not any(argument.startswith("-DLAPACK_WORKS=") for argument in sundials)
    assert not any(argument.startswith("-DLAPACK_LIBRARIES=") for argument in sundials)
    assert "-DENABLE_LAPACK=ON" in sundials
    assert "-DENABLE_LAPACK=OFF" not in sundials
    for expected in (
        "-DSUNDIALS_INDEX_SIZE=32", "-DENABLE_KLU=ON", "-DENABLE_OPENMP=ON",
        "-DENABLE_LAPACK=ON", "-DBUILD_IDAS=ON", "-DBUILD_IDA=OFF",
        "-DBUILD_CVODE=OFF", "-DBUILD_CVODES=OFF", "-DBUILD_ARKODE=OFF",
        "-DBUILD_KINSOL=OFF", "-DBLA_VENDOR=Intel10_64lp_seq", "-DBLA_SIZEOF_INTEGER=4",
    ):
        assert expected in sundials
    for command in cmake_commands:
        assert f"-DCMAKE_BUILD_RPATH={output / 'prefix/lib'}" in command
        assert f"-DCMAKE_INSTALL_RPATH={output / 'prefix/lib'}" in command
    assert all("setup.py" not in " ".join(command) for command, _ in calls)
    assert all("install_KLU_Sundials.py" not in " ".join(command) for command, _ in calls)
    assert all(not (command and command[0].startswith("pip")) for command, _ in calls)
    assert not any(command and Path(command[0]).name == "strip" for command, _ in calls)
    assert not {"patch", "make", "ninja"}.intersection(tool_lookups)
    assert ("readelf" in tool_lookups) is localize_symbols
    apply_command, apply_cwd = next((command, cwd) for command, cwd in calls
                                    if command[:2] == ["/usr/bin/git", "apply"])
    assert apply_command[2:4] == ["--unsafe-paths", "--directory"]
    assert apply_command[4] == str(output / "source")
    assert apply_cwd == project


def test_patch_hash_mismatch_fails_before_source_or_output(tmp_path, monkeypatch):
    project, config, config_path, patch, *_ = _make_contract_tree(tmp_path)
    monkeypatch.setattr(module, "PROJECT_ROOT", project)
    config["patch_sha256"] = "0" * 64
    config_path.write_text(json.dumps(config), encoding="utf-8")
    output = tmp_path / "no-build"
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("subprocess before patch check"))
    _slurm_environment(monkeypatch)

    with pytest.raises(ValueError, match="patch.*SHA"):
        module.main([
            "--config", str(config_path),
            "--pybammsolvers-root", str(tmp_path / "missing-parent"),
            "--sundials-root", str(tmp_path / "missing-sundials"),
            "--suitesparse-root", str(tmp_path / "missing-suite"),
            "--cmake", str(tmp_path / "missing-cmake"),
            "--ninja", str(tmp_path / "missing-ninja"),
            "--pybind11-dir", str(tmp_path / "missing-pybind"),
            "--output-dir", str(output),
        ])
    assert not output.exists()


def test_existing_output_is_never_overwritten(tmp_path, monkeypatch):
    _, _, config_path, *_ = _make_contract_tree(tmp_path)
    output = tmp_path / "existing"
    output.mkdir()
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("source read before output refusal"))
    _slurm_environment(monkeypatch)
    with pytest.raises(ValueError, match="already exists"):
        module.main([
            "--config", str(config_path),
            "--pybammsolvers-root", str(tmp_path / "missing-parent"),
            "--sundials-root", str(tmp_path / "missing-sundials"),
            "--suitesparse-root", str(tmp_path / "missing-suite"),
            "--cmake", str(tmp_path / "missing-cmake"),
            "--ninja", str(tmp_path / "missing-ninja"),
            "--pybind11-dir", str(tmp_path / "missing-pybind"),
            "--output-dir", str(output),
        ])



def test_approved_build_refuses_login_node_before_source_access(tmp_path, monkeypatch):
    _, _, config_path, *_ = _make_contract_tree(tmp_path)
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("launched process on login node"))
    output = tmp_path / "uncreated"
    with pytest.raises(ValueError, match="CPUcompute Slurm job"):
        module.main([
            "--config", str(config_path), "--output-dir", str(output),
            "--pybammsolvers-root", "missing", "--sundials-root", "missing",
            "--suitesparse-root", "missing", "--cmake", "missing", "--ninja", "missing",
            "--pybind11-dir", "missing",
        ])
    assert not output.exists()


def test_nonlinear_diagnostic_mode_requires_its_explicit_cli_flag():
    args = module._parser().parse_args([
        "--config", "contract.json", "--output-dir", "job",
        "--nonlinear-diagnostic", "--sundials-root", "sources/sundials",
    ])
    assert args.nonlinear_diagnostic is True
    assert args.sundials_root == "sources/sundials"


def test_nonlinear_diagnostic_refuses_closed_budget_before_source_output_or_subprocess(
    tmp_path, monkeypatch
):
    config_path = tmp_path / "closed.json"
    config_path.write_text(json.dumps({"nonlinear_diagnostic": {
        "purpose": "cell_1_native_idas_nonlinear_diagnostic",
        "method_approved": True,
        "method_authorization": {"source": "mock approval", "scope": "method and code"},
        "execution_approved": False,
        "authorization": None,
        "budget_consumed": False,
    }}), encoding="utf-8")
    output = tmp_path / "must-not-exist"
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("subprocess before execution gate"))
    with pytest.raises(ValueError, match="execution_approved"):
        module.main([
            "--config", str(config_path), "--output-dir", str(output),
            "--nonlinear-diagnostic", "--sundials-root", str(tmp_path / "missing-sundials"),
        ])
    assert not output.exists()


def test_nonlinear_diagnostic_requires_explicit_sundials_root_before_input_access(tmp_path, monkeypatch):
    config_path = tmp_path / "missing-root.json"
    config_path.write_text("{}", encoding="utf-8")
    output = tmp_path / "must-not-exist"
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("subprocess without explicit source root"))
    with pytest.raises(SystemExit):
        module.main([
            "--config", str(config_path), "--output-dir", str(output),
            "--nonlinear-diagnostic",
        ])
    assert not output.exists()


def _make_nonlinear_inputs_tree(tmp_path: Path, *, execution_approved=False):
    project = tmp_path / "nls-project"
    for directory in ("configs", "scripts", "slurm", "src/degradation", "results/base", "scratch/tools"):
        (project / directory).mkdir(parents=True, exist_ok=True)
    real_project = Path(module.__file__).resolve().parents[1]
    for relative in (
        "scripts/joule_mj1_native_error_test_build.py",
        "scripts/joule_mj1_7d_rpt_diagnostic.py",
        "slurm/joule_mj1_native_error_test_build.sbatch",
        "src/degradation/joule_mj1_idas_nonlinear_diagnostic.py",
    ):
        target = project / relative
        target.write_bytes((real_project / relative).read_bytes())

    pristine_c = b"pristine sundials idas.c\n"
    base_c = b"39302 original LTE observer patched idas.c\n"
    patched_c = b"39302 plus NLS diagnostic patched idas.c\n"
    old_patch = project / "src/degradation/joule_mj1_idas_error_test.patch"
    old_patch.write_text("".join(
        f"diff --git a/sundials/{path} b/sundials/{path}\n--- a/sundials/{path}\n+++ b/sundials/{path}\n"
        for path in ("include/idas/idas.h", "src/idas/idas.c", "src/idas/idas_impl.h", "src/idas/idas_io.c")
    ), encoding="utf-8")
    new_patch = project / module.NONLINEAR_PATCH_PATH
    new_patch.write_text("".join(
        f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n"
        for path in ("src/idas/idas.c", "src/idas/idas_impl.h", "src/idas/idas_nls.c")
    ), encoding="utf-8")

    base_root = project / "results/base/39302"
    extension = base_root / "python/pybammsolvers/idaklu.cpython-311-x86_64-linux-gnu.so"
    package_file = extension.parent / "__init__.py"
    extension.parent.mkdir(parents=True)
    extension.write_bytes(b"old idaklu extension")
    package_file.write_text("__version__ = '0.6.0'\n", encoding="utf-8")
    base_idas = base_root / "prefix/lib/libsundials_idas.so.6.3.0"
    base_idas.parent.mkdir(parents=True)
    base_idas.write_bytes(b"old IDAS library")
    base_core = base_root / "prefix/lib/libsundials_core.so.7.3.0"
    base_core.write_bytes(b"old private SUNDIALS core")
    c_source = base_root / "source/sundials/src/idas/idas.c"
    c_source.parent.mkdir(parents=True)
    c_source.write_bytes(base_c)
    extra_sources = {path: {"base": f"base {path}\n".encode(),
                            "patched": f"rate observer {path}\n".encode()}
                     for path in ("src/idas/idas_impl.h", "src/idas/idas_nls.c")}
    for relative, row in extra_sources.items():
        (base_root / "source/sundials" / relative).write_bytes(row["base"])

    export_audit = base_root / "export_audit.json"
    export_audit_data = {"status": "import_property_verified", "static_export_check": {"accepted": True},
                         "import": {"returncode": 0, "solver_api_called": False}}
    export_audit.write_text(json.dumps(export_audit_data), encoding="utf-8")
    import_check = base_root / "import_check.json"
    import_check_data = {
        "command": [sys.executable, "-B", "-u", "-X", "faulthandler", "-c",
                    module._import_check_code(package_file.resolve(), extension.resolve())],
        "cwd": str(base_root), "environment": {
            "LD_LIBRARY_PATH": str(base_root / "prefix/lib") + ":/casadi/lib",
            "PYTHONPATH": str(base_root / "python") + ":src:."},
        "extension_import_verified": True, "loader_debug": "bindings", "returncode": 0,
        "solver_api_called": False,
    }
    import_check.write_text(json.dumps(import_check_data), encoding="utf-8")

    git = project / "scratch/tools/git"
    cmake = project / "scratch/tools/cmake"
    ninja = project / "scratch/tools/ninja"
    cc = project / "scratch/tools/gcc"
    cxx = project / "scratch/tools/g++"
    readelf = project / "scratch/tools/readelf"
    mkl = project / "scratch/tools/libmkl_gf_lp64.so"
    for path, data in ((git, b"git"), (cmake, b"cmake"), (ninja, b"ninja"),
                       (cc, b"gcc"), (cxx, b"g++"), (readelf, b"readelf"),
                       (mkl, b"mkl")):
        path.write_bytes(data)
        path.chmod(0o755)
    pybind_dir = project / "scratch/tools/pybind11/share/cmake/pybind11"
    pybind_dir.mkdir(parents=True)
    (pybind_dir / "pybind11Config.cmake").write_text("# mock\n", encoding="utf-8")
    (pybind_dir / "pybind11ConfigVersion.cmake").write_text('set(PACKAGE_VERSION "3.0.1")\n', encoding="utf-8")
    casadi_dir = project / "scratch/tools/casadi"
    casadi_dir.mkdir()

    source_manifest = project / "src/degradation/joule_mj1_idas_error_test_sources.sha256"
    source_manifest.write_text(
        f"{_sha(pristine_c)}  sundials:src/idas/idas.c\n"
        f"{_sha(old_patch.read_bytes())}  patch:src/degradation/joule_mj1_idas_error_test.patch\n",
        encoding="utf-8")
    archive_bytes = io.BytesIO()
    with tarfile.open(fileobj=archive_bytes, mode="w") as archive:
        for name, data in (("sundials/CMakeLists.txt", b"# mock SUNDIALS\n"),
                           ("sundials/src/idas/idas.c", pristine_c),
                           *(("sundials/" + path, row["base"]) for path, row in extra_sources.items())):
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    archive_sha = _sha(archive_bytes.getvalue())
    sundials_root = project / "scratch/tools/sources/sundials"
    sundials_root.mkdir(parents=True)

    terminal_path = project / "results/base/39303/terminal_audit.json"
    terminal_path.parent.mkdir(parents=True, exist_ok=True)
    runtime_cpp = project / "scratch/tools/pp/libstdc++.so.6.0.34"
    runtime_cpp.parent.mkdir(parents=True, exist_ok=True)
    runtime_cpp.write_bytes(b"pp runtime libstdc++")
    terminal_audit = {
        "kind": "native_error_test_RPT_capture_terminal_audit", "slurm_job_id": "39303",
        "budget_closed": True,
        "counts": {"rpt_batch_attempts": 1, "rpt_step_attempts": 2,
                   "full_rpt_protocol_attempts": 0, "m_cycle_attempts": 0},
        "native_error_test": {"native_terminal_flag": -4, "solution_flag": -4,
                              "reason": "no_main_state_reject"},
        "runtime_native_source": {"runtime_cpp": {
            "path": str(runtime_cpp), "sha256": _sha(runtime_cpp.read_bytes()),
            "observed_in_proc_maps": True}},
    }
    terminal_path.write_text(json.dumps(terminal_audit, indent=2), encoding="utf-8")
    terminal_sha = _sha(terminal_path.read_bytes())
    parent_terminal_path = project / "results/base/39302/terminal_audit.json"
    parent_terminal_path.parent.mkdir(parents=True, exist_ok=True)
    parent_terminal_path.write_text("{}\n", encoding="utf-8")

    tools = {
        "cmake": {"path": str(cmake), "version": "3.27.9", "sha256": _sha(cmake.read_bytes())},
        "ninja": {"path": str(ninja), "version": NINJA_VERSION, "sha256": _sha(ninja.read_bytes())},
        "pybind11": {"cmake_dir": str(pybind_dir), "version": "3.0.1"},
        "compilers": {"cc": {"path": str(cc), "version": "gcc 9.3.0", "sha256": _sha(cc.read_bytes())},
                      "cxx": {"path": str(cxx), "version": "g++ 9.3.0", "sha256": _sha(cxx.read_bytes())}},
        "readelf": {"path": str(readelf), "sha256": _sha(readelf.read_bytes())},
        "lapack_probe_library": {"path": str(mkl), "sha256": _sha(mkl.read_bytes())},
        "python": {"path": sys.executable, "version": sys.version.split()[0]},
        "casadi_version": "3.7.2", "casadi_library_dir": str(casadi_dir),
    }
    manifest_path = base_root / "build_manifest.json"
    old_prefix = base_root / "prefix"
    configure_command = [
        str(cmake), "-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={ninja}",
        "-S", str(base_root / "source/sundials"), "-B", str(base_root / "build/sundials"),
        f"-DCMAKE_INSTALL_PREFIX={old_prefix}", "-DCMAKE_INSTALL_LIBDIR=lib",
        "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_POSITION_INDEPENDENT_CODE=ON",
        f"-DCMAKE_BUILD_RPATH={old_prefix / 'lib'}", f"-DCMAKE_INSTALL_RPATH={old_prefix / 'lib'}",
        f"-DCMAKE_C_COMPILER={cc}", f"-DCMAKE_CXX_COMPILER={cxx}",
        "-DSUNDIALS_INDEX_SIZE=32", "-DSUNDIALS_PRECISION=DOUBLE", "-DBUILD_ARKODE=OFF",
        "-DBUILD_CVODE=OFF", "-DBUILD_CVODES=OFF", "-DBUILD_IDA=OFF", "-DBUILD_IDAS=ON",
        "-DBUILD_KINSOL=OFF", "-DBUILD_SHARED_LIBS=ON", "-DBUILD_STATIC_LIBS=OFF",
        "-DENABLE_KLU=ON", "-DENABLE_LAPACK=ON", "-DBLA_VENDOR=Intel10_64lp_seq",
        "-DBLA_SIZEOF_INTEGER=4", f"-DLAPACK_mkl_lapack_LIBRARY:FILEPATH={mkl}",
        f"-DSuiteSparse_ROOT={old_prefix}", f"-DCMAKE_PREFIX_PATH={old_prefix}",
        f"-DKLU_INCLUDE_DIR={old_prefix / 'include/suitesparse'}", f"-DKLU_LIBRARY_DIR={old_prefix / 'lib'}",
    ]
    manifest = {
        "purpose": "cell_1_native_error_test_observer_build", "status": "built_and_property_checked",
        "source_commits": COMMITS.copy(), "source_blob_sha256": {"sundials:src/idas/idas.c": _sha(pristine_c)},
        "solver_api_called": False, "integrations_or_ic_solves": 0,
        "dfn_builds_or_solves": 0, "training_runs": 0, "installed_into_pp": False,
        "extension": {"path": str(extension.relative_to(base_root)), "sha256": _sha(extension.read_bytes())},
        "source_archive_sha256": {"sundials": archive_sha},
        "patch_sha256": _sha(old_patch.read_bytes()), "source_manifest_sha256": _sha(source_manifest.read_bytes()),
        "symbol_localization": {
            "static_export_check": {"accepted": True}, "export_audit": str(export_audit),
            "export_audit_sha256": _sha(export_audit.read_bytes()),
            "import_check": str(import_check), "import_check_sha256": _sha(import_check.read_bytes()),
        },
        "dependency_libraries": [
            {"path": str(base_idas), "sha256": _sha(base_idas.read_bytes())},
            {"path": str(base_core), "sha256": _sha(base_core.read_bytes())},
        ],
        "tools": tools,
        "commands": [
            {"argv": [str(git), "-C", str(sundials_root), "archive", "--format=tar",
                       "--prefix=sundials/", COMMITS["sundials"]]},
            {"argv": configure_command},
        ],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest_sha = _sha(manifest_path.read_bytes())
    base_capture = {
        "execution_approved": False,
        "budget_consumed": {"slurm_job_id": "39303", "state": "FAILED",
                             "terminal_audit": str(terminal_path.relative_to(project))},
        "terminal_audit": str(parent_terminal_path.relative_to(project)),
        "terminal_audit_sha256": _sha(parent_terminal_path.read_bytes()),
        "extension_sha256": manifest["extension"]["sha256"],
        "build_manifest_sha256": manifest_sha,
    }
    config = {
        "purpose": "cell_1_native_error_test_observer_build",
        "patch": str(old_patch.relative_to(project)), "patch_sha256": _sha(old_patch.read_bytes()),
        "source_manifest": str(source_manifest.relative_to(project)),
        "source_manifest_sha256": _sha(source_manifest.read_bytes()),
        "cmake_version": "3.27.9", "cmake_sha256": _sha(cmake.read_bytes()),
        "ninja_version": NINJA_VERSION, "ninja_sha256": _sha(ninja.read_bytes()),
        "pybind11_version": "3.0.1", "pybind11_tree_sha256": "0" * 64,
        "build_backend": {"python_major_minor": ".".join(sys.version.split()[0].split(".")[:2]),
                          "casadi_version": "3.7.2"},
        "rpt_capture": base_capture,
    }
    diagnostic = {
        "purpose": module.NONLINEAR_DIAGNOSTIC_PURPOSE,
        "method_approved": True,
        "method_authorization": {"source": "mock method approval", "scope": "mock-only"},
        "execution_approved": execution_approved,
        "authorization": ({"source": "mock execution approval", "scope": "one mock run"}
                          if execution_approved else None),
        "budget_consumed": False,
        "resources": module.NONLINEAR_DIAGNOSTIC_RESOURCES.copy(),
        "scope": module.NONLINEAR_DIAGNOSTIC_SCOPE.copy(),
        "base_build_manifest": str(manifest_path.relative_to(project)),
        "base_build_manifest_sha256": manifest_sha,
        "base_rpt_capture_sha256": module._canonical_sha256(base_capture),
        "base_terminal_audit": str(terminal_path.relative_to(project)),
        "base_terminal_audit_sha256": terminal_sha,
        "patch": module.NONLINEAR_PATCH_PATH, "patch_sha256": _sha(new_patch.read_bytes()),
        "base_sundials_c_sha256": _sha(base_c), "patched_sundials_c_sha256": _sha(patched_c),
        "additional_sundials_sources": {
            path: {"base_sha256": _sha(row["base"]), "patched_sha256": _sha(row["patched"])}
            for path, row in extra_sources.items()
        },
    }
    for key, relative in module.NONLINEAR_SOURCE_SHA_PATHS.items():
        diagnostic[key] = _sha((project / relative).read_bytes())
    config["nonlinear_diagnostic"] = diagnostic
    config_path = project / "configs/joule_mj1_7d_native_error_test.json"
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return {"project": project, "config": config, "config_path": config_path,
            "manifest": manifest, "manifest_path": manifest_path, "terminal_path": terminal_path,
            "base_capture": base_capture, "archive_bytes": archive_bytes.getvalue(),
            "pristine_c": pristine_c, "base_c": base_c, "patched_c": patched_c,
            "extra_sources": extra_sources,
            "extension": extension, "base_idas": base_idas, "runtime_cpp": runtime_cpp,
            "base_core": base_core,
            "tools": tools, "sundials_root": sundials_root}


def test_nonlinear_inputs_helper_reads_closed_sources_without_subprocess(tmp_path, monkeypatch):
    tree = _make_nonlinear_inputs_tree(tmp_path, execution_approved=False)
    monkeypatch.setattr(module, "PROJECT_ROOT", tree["project"])
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("read-only input verifier launched subprocess"))
    tree["sundials_root"].rmdir()
    inputs = module._nonlinear_diagnostic_inputs(tree["config"], tree["config_path"])
    assert inputs["nonlinear_diagnostic"] == tree["config"]["nonlinear_diagnostic"]
    assert inputs["base_manifest"]["purpose"] == "cell_1_native_error_test_observer_build"
    assert inputs["terminal_audit"]["slurm_job_id"] == "39303"
    assert inputs["base_capture"] == tree["base_capture"]


def test_nonlinear_diagnostic_contract_is_an_explicit_method_and_execution_gate(tmp_path):
    closed = _make_nonlinear_inputs_tree(tmp_path / "closed", execution_approved=False)
    with pytest.raises(ValueError, match="execution_approved"):
        module._nonlinear_diagnostic_contract(closed["config"])
    approved = _make_nonlinear_inputs_tree(tmp_path / "approved", execution_approved=True)
    assert module._nonlinear_diagnostic_contract(approved["config"]) == approved["config"]["nonlinear_diagnostic"]


def test_nonlinear_source_patch_filter_keeps_only_original_sundials_files(tmp_path):
    patch = tmp_path / "observer.patch"
    sections = [
        "diff --git a/src/pybammsolvers/idaklu.cpp b/src/pybammsolvers/idaklu.cpp\n"
        "--- a/src/pybammsolvers/idaklu.cpp\n+++ b/src/pybammsolvers/idaklu.cpp\n"
    ]
    for path in ("include/idas/idas.h", "src/idas/idas.c", "src/idas/idas_impl.h", "src/idas/idas_io.c"):
        sections.append(f"diff --git a/sundials/{path} b/sundials/{path}\n"
                        f"--- a/sundials/{path}\n+++ b/sundials/{path}\n")
    patch.write_text("".join(sections), encoding="utf-8")
    filtered, paths = module._sundials_patch_only(patch, tmp_path / "sundials.patch")
    assert paths == ["include/idas/idas.h", "src/idas/idas.c", "src/idas/idas_impl.h", "src/idas/idas_io.c"]
    assert "pybammsolvers" not in filtered.read_text(encoding="utf-8")
    assert "a/src/idas/idas.c" in filtered.read_text(encoding="utf-8")


@pytest.mark.parametrize("failure_stage", [None, "static", "import", "capture", "capture_no_output"])
def test_nonlinear_diagnostic_one_archive_build_import_and_capture(tmp_path, monkeypatch, failure_stage):
    tree = _make_nonlinear_inputs_tree(tmp_path, execution_approved=True)
    project, output = tree["project"], tmp_path / "new-native-build"
    monkeypatch.setattr(module, "PROJECT_ROOT", project)
    _slurm_environment(monkeypatch)
    monkeypatch.setenv("SLURMD_NODENAME", "c10")
    monkeypatch.setenv("SLURM_JOB_ID", "39400")

    base_tools = tree["manifest"]["tools"]
    toolchain = {
        "cmake": Path(base_tools["cmake"]["path"]), "cmake_version": "3.27.9",
        "ninja": Path(base_tools["ninja"]["path"]), "ninja_version": NINJA_VERSION,
        "ninja_sha256": base_tools["ninja"]["sha256"],
        "lapack_probe_library": Path(base_tools["lapack_probe_library"]["path"]),
        "lapack_probe_library_sha256": base_tools["lapack_probe_library"]["sha256"],
        "pybind_dir": Path(base_tools["pybind11"]["cmake_dir"]), "pybind_version": "3.0.1",
        "pybind_tree_sha256": "mock", "cc": Path(base_tools["compilers"]["cc"]["path"]),
        "cxx": Path(base_tools["compilers"]["cxx"]["path"]),
        "compiler_versions": {"cc": "gcc 9.3.0", "cxx": "g++ 9.3.0"},
        "casadi_version": "3.7.2", "casadi_library_dir": Path(base_tools["casadi_library_dir"]),
        "git": Path(tree["manifest"]["commands"][0]["argv"][0]),
        "readelf": Path(base_tools["readelf"]["path"]),
        "readelf_sha256": base_tools["readelf"]["sha256"],
    }
    toolchain_calls = []

    def fake_toolchain(args, config, records):
        toolchain_calls.append((args, config, records))
        return toolchain

    monkeypatch.setattr(module, "_toolchain", fake_toolchain)
    calls = []
    export_text = (
        "Symbol table '.dynsym' contains 2 entries:\n"
        "Num: Value Size Type Bind Vis Ndx Name\n"
        "  1: 0000000000001000 0 FUNC GLOBAL DEFAULT 12 IDASolve\n"
    )

    def fake_run(command, *, cwd=None, env=None, capture_output=False, text=False,
                 stdout=None, stderr=None, check=False):
        argv = [str(item) for item in command]
        calls.append((argv, Path(cwd) if cwd else None, env))
        if argv[:2] == [str(toolchain["git"]), "-C"] and "archive" in argv:
            assert Path(argv[2]) == tree["sundials_root"]
            stdout.write(tree["archive_bytes"])
            return SimpleNamespace(returncode=0, stdout=None, stderr=b"")
        if argv[:2] == [str(toolchain["git"]), "apply"]:
            assert argv[2:5] == ["--unsafe-paths", "--directory", str(output / "source/sundials")]
            patch_path = Path(argv[-1])
            source_c = output / "source/sundials/src/idas/idas.c"
            source_c.write_bytes(tree["base_c"] if "original-sundials" in patch_path.name else tree["patched_c"])
            if "original-sundials" not in patch_path.name:
                for relative, row in tree["extra_sources"].items():
                    (output / "source/sundials" / relative).write_bytes(row["patched"])
            if stdout is not None:
                stdout.write("mock patch applied\n")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if argv and argv[0] == str(toolchain["cmake"]) and "-S" in argv:
            if stdout is not None:
                stdout.write("mock configure\n")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if argv and argv[0] == str(toolchain["cmake"]) and "--build" in argv:
            candidate = output / "build/sundials/src/idas/libsundials_idas.so.6.3.0"
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(b"candidate IDAS BETABATTERY_IDAS_NLS_FAILURE")
            stdout.write("mock target build\n")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if argv and argv[0] == str(toolchain["readelf"]):
            candidate = Path(argv[-1]).name == "libsundials_idas.so.6.3.0" and "build" in Path(argv[-1]).parts
            symbols = export_text
            if failure_stage == "static" and candidate:
                symbols = export_text.replace("IDASolve", "ChangedExport")
            return SimpleNamespace(returncode=0, stdout=symbols, stderr="")
        if argv and argv[0] == sys.executable and "-c" in argv:
            code = argv[argv.index("-c") + 1]
            assert "/proc/self/maps" in code
            assert "error_test_snapshot" in code
            assert "IDASolve" not in code
            if failure_stage == "import":
                stdout.write("mock import crash\n")
                return SimpleNamespace(returncode=-11, stdout="", stderr="")
            for name, path in (
                ("new_idas", output / "prefix/lib/libsundials_idas.so.6.3.0"),
                ("original_extension", tree["extension"]),
                ("pp_libstdcxx", tree["runtime_cpp"]),
                ("original_private:libsundials_core.so.7.3.0", tree["base_core"]),
            ):
                stdout.write(f"runtime_map_hit={name}={path.resolve()}\n")
            stdout.write("import_property_and_runtime_maps_verified\n")
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        if argv and argv[0] == sys.executable and "scripts/joule_mj1_7d_rpt_diagnostic.py" in argv:
            assert argv[argv.index("--native-log") + 1] == str(output / "logs/rpt-capture.err")
            assert "LD_DEBUG" not in env
            assert all(env[name] == "4" for name in (
                "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"))
            capture_dir = Path(argv[argv.index("--output-dir") + 1])
            if failure_stage != "capture_no_output":
                capture_dir.mkdir()
            stdout.write("mock RPT CLI output\n")
            stderr.write("mock native diagnostic stderr\n")
            return SimpleNamespace(returncode=2 if failure_stage == "capture" else 0, stdout="", stderr="")
        raise AssertionError(f"unexpected nonlinear diagnostic subprocess: {argv}")

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    invoke = lambda: module.main([
        "--config", str(tree["config_path"]), "--output-dir", str(output),
        "--nonlinear-diagnostic", "--sundials-root", str(tree["sundials_root"]),
    ])
    if failure_stage == "static":
        with pytest.raises(RuntimeError, match="static ABI/marker gate"):
            invoke()
    elif failure_stage == "import":
        with pytest.raises(RuntimeError, match="returncode=-11"):
            invoke()
    elif failure_stage == "capture":
        assert invoke() == 2
    elif failure_stage == "capture_no_output":
        with pytest.raises(RuntimeError, match="without creating its capture output"):
            invoke()
    else:
        assert invoke() == 0

    static_audit = json.loads((output / "logs/static_abi_audit.json").read_text(encoding="utf-8"))
    assert static_audit["accepted"] is (failure_stage != "static")
    assert len([call for call in calls if "archive" in call[0]]) == 1
    assert len([call for call in calls if "apply" in call[0]]) == 2
    assert len([call for call in calls if call[0][0] == str(toolchain["cmake"]) and "-S" in call[0]]) == 1
    build_calls = [call[0] for call in calls if call[0][0] == str(toolchain["cmake"]) and "--build" in call[0]]
    assert len(build_calls) == 1 and build_calls[0][build_calls[0].index("--target") + 1] == "sundials_idas_shared"
    configure = next(call[0] for call in calls if call[0][0] == str(toolchain["cmake"]) and "-S" in call[0])
    assert configure[configure.index("-S") + 1] == str(output / "source/sundials")
    assert configure[configure.index("-B") + 1] == str(output / "build/sundials")
    assert "-DBUILD_IDAS=ON" in configure and "-DENABLE_KLU=ON" in configure
    assert f"-DSuiteSparse_ROOT={tree['manifest_path'].parent / 'prefix'}" in configure
    assert f"-DCMAKE_INSTALL_PREFIX={output / 'prefix'}" in configure
    import_calls = [call for call in calls if call[0][0] == sys.executable and "-c" in call[0]]
    capture_calls = [call for call in calls if call[0][0] == sys.executable and "scripts/joule_mj1_7d_rpt_diagnostic.py" in call[0]]
    assert len(import_calls) == (0 if failure_stage == "static" else 1)
    assert len(capture_calls) == (0 if failure_stage in ("static", "import") else 1)
    assert len(toolchain_calls) == 1
    if failure_stage == "static":
        assert not (output / "prefix/lib").exists()
    else:
        assert (output / "prefix/lib/libsundials_idas.so.6.3.0").is_file()
        assert (output / "prefix/lib/libsundials_idas.so.6").is_symlink()
        assert sorted(path.name for path in (output / "prefix/lib").iterdir()) == [
            "libsundials_idas.so.6", "libsundials_idas.so.6.3.0",
        ]
    if failure_stage == "static":
        assert not (output / "build_manifest.json").exists()
        assert not (output / "rpt_capture.json").exists()
    else:
        manifest_path = output / "build_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        import_report = json.loads((output / "logs/import_check.json").read_text(encoding="utf-8"))
        assert import_report["returncode"] == (-11 if failure_stage == "import" else 0)
        if failure_stage == "import":
            assert manifest["status"] == "import_failed"
            assert not (output / "rpt_capture.json").exists()
        else:
            capture_report = json.loads((output / "rpt_capture.json").read_text(encoding="utf-8"))
            assert capture_report["returncode"] == (2 if failure_stage == "capture" else 0)
            assert capture_report["solver_api_called"] is None
            assert capture_report["solver_api_call_authorized"] is True
            assert capture_report["build_manifest_sha256"] == _sha(manifest_path.read_bytes())
            if failure_stage == "capture":
                assert capture_report["status"] == "failed"
            elif failure_stage == "capture_no_output":
                assert capture_report["status"] == "missing_capture_output"
            else:
                assert capture_report["status"] == "completed"
        if failure_stage is None:
            assert manifest["status"] == "static_abi_and_import_verified"
            assert import_report["verified"] is True
            assert all(manifest["runtime_mapping"][key] for key in (
                "new_idas", "original_extension", "pp_libstdcxx", "original_private_dependencies"))


def test_rate_observer_private_source_hashes_reject_drift(tmp_path):
    root = tmp_path / "sundials"
    extra = {}
    for relative in ("src/idas/idas_impl.h", "src/idas/idas_nls.c"):
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(relative.encode())
        extra[relative] = {"base_sha256": _sha(path.read_bytes()),
                           "patched_sha256": _sha(path.read_bytes())}
    diagnostic = {"additional_sundials_sources": extra}
    assert module._verify_rate_observer_sources(root, diagnostic, "base") == {
        path: entry["base_sha256"] for path, entry in extra.items()
    }
    (root / "src/idas/idas_nls.c").write_bytes(b"changed CTest")
    with pytest.raises(ValueError, match="idas_nls.c"):
        module._verify_rate_observer_sources(root, diagnostic, "base")


@pytest.mark.parametrize(("execution_approved", "budget_consumed", "error"), [
    (False, False, "execution_approved"), (True, True, "budget is consumed"),
])
def test_corrected_trial_build_refuses_closed_budget_before_slurm_or_inputs(
    tmp_path, monkeypatch, execution_approved, budget_consumed, error
):
    contract = {
        "purpose": "cell_1_native_error_test_observer_build",
        "positive_current_candidate": {
            "corrected_trial_observer": {
                "purpose": "cell_1_negative_current_corrected_trial_observer",
                "method_approved": True,
                "method_authorization": {"source": "mock method approval", "scope": "patch development"},
                "execution_approved": execution_approved,
                "authorization": ({"source": "mock authorization", "scope": "mock only"}
                                  if execution_approved else None),
                "budget_consumed": budget_consumed,
            },
        },
    }
    config_path = tmp_path / "corrected_trial_contract.json"
    config_path.write_text(json.dumps(contract), encoding="utf-8")
    output = tmp_path / "should-not-exist"
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("subprocess before gate"))

    with pytest.raises(ValueError, match=error):
        module.main([
            "--config", str(config_path), "--output-dir", str(output), "--corrected-trial-build",
        ])

    assert not output.exists()


def _make_corrected_trial_build_tree(tmp_path: Path, *, execution_approved=True):
    project = tmp_path / "project"
    (project / "src/degradation").mkdir(parents=True)
    (project / "slurm").mkdir()
    (project / "scripts").mkdir()
    (project / "configs").mkdir()
    source_data = {}
    for relative in module.CORRECTED_TRIAL_SOURCE_FILES:
        pristine = f"pristine {relative}\n".encode()
        base = (pristine if relative.endswith("idas_nls.c") else f"base {relative}\n".encode())
        patched = f"patched {relative}\n".encode()
        source_data[relative] = {
            "pristine": pristine, "base": base, "patched": patched,
        }

    base_patch_path = project / module.PATCH_PATH
    base_patch_path.parent.mkdir(parents=True, exist_ok=True)
    base_patch_paths = (
        "include/idas/idas.h", "src/idas/idas.c", "src/idas/idas_impl.h", "src/idas/idas_io.c",
    )
    base_patch_path.write_text("".join(
        f"diff --git a/sundials/{relative} b/sundials/{relative}\n"
        f"--- a/sundials/{relative}\n+++ b/sundials/{relative}\n"
        for relative in base_patch_paths
    ), encoding="utf-8")
    observer_patch_path = project / module.NONLINEAR_PATCH_PATH
    observer_patch_path.write_text("".join(
        f"diff --git a/{relative} b/{relative}\n--- a/{relative}\n+++ b/{relative}\n"
        for relative in module.CORRECTED_TRIAL_SOURCE_FILES
    ), encoding="utf-8")

    tools_root = tmp_path / "tools"
    tool_paths = {}
    for name in ("cmake", "ninja", "cc", "cxx", "readelf", "git"):
        path = tools_root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"mock {name}".encode())
        path.chmod(0o755)
        tool_paths[name] = path
    lapack = tools_root / "libmkl_gf_lp64.so"
    lapack.write_bytes(b"mock MKL library")

    manifest_path = project / "results/native_build/39302/build_manifest.json"
    manifest_root = manifest_path.parent
    base_source_root = manifest_root / "source/sundials"
    base_build_root = manifest_root / "build/sundials"
    base_prefix = manifest_root / "prefix"
    base_source_sha = {}
    pristine_sha = {}
    for relative, row in source_data.items():
        source_path = base_source_root / relative
        source_path.parent.mkdir(parents=True, exist_ok=True)
        source_path.write_bytes(row["base"])
        base_source_sha[relative] = _sha(row["base"])
        pristine_sha[f"sundials:{relative}"] = _sha(row["pristine"])

    archive_sha = _sha(b"mock pinned SUNDIALS archive")
    build_args = [
        str(tool_paths["cmake"]), "-G", "Ninja",
        f"-DCMAKE_MAKE_PROGRAM={tool_paths['ninja']}", "-S", str(base_source_root),
        "-B", str(base_build_root), f"-DCMAKE_INSTALL_PREFIX={base_prefix}",
        "-DCMAKE_INSTALL_LIBDIR=lib", "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_BUILD_RPATH={base_prefix / 'lib'}",
        f"-DCMAKE_INSTALL_RPATH={base_prefix / 'lib'}",
        f"-DCMAKE_C_COMPILER={tool_paths['cc']}",
        f"-DCMAKE_CXX_COMPILER={tool_paths['cxx']}",
        "-DSUNDIALS_INDEX_SIZE=32", "-DBUILD_IDAS=ON",
    ]
    archive_args = [str(tool_paths["git"]), "-C", str(tools_root / "sundials"),
        "archive", "--format=tar", "--prefix=sundials/", COMMITS["sundials"]]
    base_manifest = {
        "purpose": "cell_1_native_error_test_observer_build",
        "status": "built_and_property_checked",
        "source_commits": COMMITS.copy(),
        "patch_sha256": _sha(base_patch_path.read_bytes()),
        "source_archive_sha256": {"sundials": archive_sha},
        "source_blob_sha256": {
            key: digest for key, digest in pristine_sha.items()
            if key != "sundials:src/idas/idas_nls.c"
        },
        "solver_api_called": False, "dfn_builds_or_solves": 0,
        "integrations_or_ic_solves": 0, "training_runs": 0, "installed_into_pp": False,
        "tools": {
            "cmake": {"path": str(tool_paths["cmake"]), "sha256": _sha(tool_paths["cmake"].read_bytes())},
            "ninja": {"path": str(tool_paths["ninja"]), "sha256": _sha(tool_paths["ninja"].read_bytes())},
            "compilers": {
                "cc": {"path": str(tool_paths["cc"]), "sha256": _sha(tool_paths["cc"].read_bytes())},
                "cxx": {"path": str(tool_paths["cxx"]), "sha256": _sha(tool_paths["cxx"].read_bytes())},
            },
            "readelf": {"path": str(tool_paths["readelf"]), "sha256": _sha(tool_paths["readelf"].read_bytes())},
            "lapack_probe_library": {"path": str(lapack), "sha256": _sha(lapack.read_bytes())},
        },
        "commands": [
            {"argv": archive_args}, {"argv": build_args, "cwd": str(manifest_root / "source")},
        ],
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(base_manifest, sort_keys=True), encoding="utf-8")

    reference = project / "results/native_build/39359/prefix/lib/libsundials_idas.so.6.3.0"
    reference.parent.mkdir(parents=True, exist_ok=True)
    reference.write_bytes(b"mock 39359 IDAS reference")
    entry_sources = {}
    for relative in module.CORRECTED_TRIAL_ENTRY_SOURCES:
        path = project / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"entry source {relative}\n".encode())
        entry_sources[relative] = _sha(path.read_bytes())

    diagnostic = {
        "purpose": module.CORRECTED_TRIAL_BUILD_PURPOSE,
        "method_approved": True,
        "method_authorization": {"source": "mock method approval", "scope": "C-private patch development"},
        "execution_approved": execution_approved,
        "authorization": ({"source": "mock build authorization", "scope": "one mocked C-only build"}
                           if execution_approved else None),
        "budget_consumed": False,
        "patch": module.NONLINEAR_PATCH_PATH,
        "base_error_test_patch": module.PATCH_PATH,
        "reader": "src/degradation/joule_mj1_idas_error_test.py",
        "patch_sha256": _sha(observer_patch_path.read_bytes()),
        "base_error_test_patch_sha256": _sha(base_patch_path.read_bytes()),
        "base_build_manifest": "results/native_build/39302/build_manifest.json",
        "base_build_manifest_sha256": _sha(manifest_path.read_bytes()),
        "base_idas_library": "results/native_build/39359/prefix/lib/libsundials_idas.so.6.3.0",
        "base_idas_library_sha256": _sha(reference.read_bytes()),
        "resources": module.CORRECTED_TRIAL_BUILD_RESOURCES.copy(),
        "execution_scope": module.CORRECTED_TRIAL_BUILD_SCOPE.copy(),
        "source_files": {
            relative: {"base_sha256": _sha(row["base"]), "patched_sha256": _sha(row["patched"])}
            for relative, row in source_data.items()
        },
        "entry_source_sha256": entry_sources,
    }
    config = {
        "purpose": "cell_1_native_error_test_observer_build",
        "source_commits": COMMITS.copy(),
        "patch": module.PATCH_PATH,
        "patch_sha256": diagnostic["base_error_test_patch_sha256"],
        "positive_current_candidate": {"corrected_trial_observer": diagnostic},
    }
    config_path = project / "configs/joule_mj1_7d_native_error_test.json"
    config_path.write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    sundials_root = tools_root / "sundials"
    sundials_root.mkdir(parents=True)
    return {
        "project": project, "config": config, "config_path": config_path,
        "diagnostic": diagnostic, "base_manifest": base_manifest, "manifest_root": manifest_root,
        "source_data": source_data, "archive_sha": archive_sha,
        "tools": tool_paths, "lapack": lapack, "base_idas": reference,
        "sundials_root": sundials_root,
    }


def test_corrected_trial_build_is_one_isolated_c_target_with_static_exports_only(tmp_path, monkeypatch):
    tree = _make_corrected_trial_build_tree(tmp_path)
    monkeypatch.setattr(module, "PROJECT_ROOT", tree["project"])
    _slurm_environment(monkeypatch)
    monkeypatch.setenv("SLURMD_NODENAME", "c10")
    calls = []

    def fake_archive(root, commit, prefix, source, archives, git, records):
        assert Path(root) == tree["sundials_root"]
        assert commit == COMMITS["sundials"]
        assert prefix == "sundials/"
        records.append({"argv": [str(git), "archive", commit], "archive": "mock.tar"})
        for relative, row in tree["source_data"].items():
            destination = source / "sundials" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(row["pristine"])
        return tree["archive_sha"]

    def fake_log(command, cwd, log, records, env=None):
        command = [str(item) for item in command]
        calls.append(command)
        records.append({"argv": command, "cwd": str(cwd), "log": str(log)})
        if "apply" in command:
            patch_path = Path(command[-1])
            phase = "base" if patch_path.name == "base-error-test-sundials.patch" else "patched"
            relatives = (module.CORRECTED_TRIAL_SOURCE_FILES if phase == "patched" else
                         ("src/idas/idas.c", "src/idas/idas_impl.h", "src/idas/idas_io.c"))
            for relative in relatives:
                row = tree["source_data"][relative]
                path = Path(command[command.index("--directory") + 1]) / relative
                path.write_bytes(row[phase])
        elif "--build" in command:
            candidate = Path(command[2]) / "src/idas/libsundials_idas.so.6.3.0"
            candidate.parent.mkdir(parents=True, exist_ok=True)
            candidate.write_bytes(module.CORRECTED_TRIAL_RECORD_MARKER + b"\0candidate")
        elif "-S" in command:
            assert "--target" not in command
        else:
            raise AssertionError(f"unexpected build subprocess: {command}")

    public_symbols = [{"value": "0000000000012345", "size": 80, "type": "FUNC",
                       "binding": "GLOBAL", "visibility": "DEFAULT", "section": "12",
                       "name": "IDASolve"}]
    readelf_output = _readelf_fixture(public_symbols)

    def fake_readelf(readelf, target, log, records):
        command = [str(readelf), "--dyn-syms", "--wide", str(target)]
        records.append({"argv": command, "log": str(log), "returncode": 0})
        return {"command": command, "log": str(log), "returncode": 0, "output": readelf_output}

    monkeypatch.setattr(module, "_archive", fake_archive)
    monkeypatch.setattr(module, "_log", fake_log)
    monkeypatch.setattr(module, "_readelf_dynsyms", fake_readelf)
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **k: pytest.fail("unexpected real subprocess"))

    output = tree["project"] / "results/corrected_trial_build/mock-job"
    result = module.main([
        "--config", str(tree["config_path"]), "--output-dir", str(output),
        "--sundials-root", str(tree["sundials_root"]), "--corrected-trial-build",
    ])

    assert result == 0
    manifest = json.loads((output / "build_manifest.json").read_text(encoding="utf-8"))
    static = json.loads((output / "logs/static_public_export_audit.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "built_static_exports_matched"
    assert static["accepted"] is True and static["reference_public_defined_exports"] == static[
        "candidate_public_defined_exports"]
    assert manifest["qualification"] == {
        "target": "sundials_idas_shared", "cpp_builds": 0, "suitesparse_builds": 0,
        "imports": 0, "idasolve_calls": 0, "ic_solves": 0,
        "dfn_builds_or_solves": 0, "integrations": 0, "training": 0,
        "installed_into_pp": False, "runtime_abi_equivalence_verified": False,
        "numerical_equivalence_verified": False, "physical_acceptance": False,
    }
    builds = [command for command in calls if "--build" in command]
    configures = [command for command in calls if "-S" in command]
    applies = [command for command in calls if "apply" in command]
    assert len(builds) == len(configures) == 1 and len(applies) == 2
    assert builds[0][builds[0].index("--target") + 1] == "sundials_idas_shared"
    assert not any("--install" in command or "pybammsolvers" in " ".join(command) for command in calls)
    assert not any("import" in command[0] or "python" in " ".join(command).lower() for command in calls)
    assert (output / "README.md").is_file()
    assert (output / "prefix/lib/libsundials_idas.so.6.3.0").is_file()
    assert (output / "prefix/lib/libsundials_idas.so.6").is_symlink()
