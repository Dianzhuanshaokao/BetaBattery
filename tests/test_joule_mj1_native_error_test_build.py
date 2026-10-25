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


@pytest.mark.parametrize("import_returncode", [0, -11])
def test_approved_build_is_pinned_bounded_and_does_not_install_or_solve(
    tmp_path, monkeypatch, import_returncode
):
    project, config, config_path, patch, source_manifest, blobs, cmake, ninja, mkl_library, pybind_dir, roots = _make_contract_tree(tmp_path)
    monkeypatch.setattr(module, "PROJECT_ROOT", project)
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

    def fake_run(command, *, cwd=None, text=False, capture_output=False, stdout=None, stderr=None, check=False, env=None):
        nonlocal extension_dir, import_calls
        command = [str(item) for item in command]
        calls.append((command, Path(cwd) if cwd else None))
        if command and Path(command[0]) == cmake and ("-S" in command or "--build" in command):
            assert env["LD_LIBRARY_PATH"].split(os.pathsep)[0] == str(output / "prefix/lib")
            assert str(casadi_dir) in env["LD_LIBRARY_PATH"].split(os.pathsep)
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
            return SimpleNamespace(returncode=0, stdout=f"libmkl_rt.so => {library} (0x0)\n", stderr="")
        if command and command[0] == sys.executable and command[1:2] == ["-c"]:
            import_calls += 1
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

    if import_returncode:
        with pytest.raises(RuntimeError, match=f"returncode={import_returncode}") as caught:
            module.main(argv)
        check_log = output / "logs/extension-import-property-check.log"
        assert f"returncode: {import_returncode}" in check_log.read_text(encoding="utf-8")
        assert f"returncode={import_returncode}" in str(caught.value)
        assert import_calls == 1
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
    cmake_commands = [command for command, _ in calls if command and Path(command[0]) == cmake and "-S" in command]
    assert len(cmake_commands) == 3
    for command in cmake_commands:
        assert command[command.index("-G") + 1] == "Ninja"
        assert f"-DCMAKE_MAKE_PROGRAM={ninja.resolve()}" in command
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
    assert not {"patch", "make", "ninja"}.intersection(tool_lookups)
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
