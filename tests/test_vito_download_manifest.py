"""Integration tests for the VITO MJ1 downloader using a local HTTP server."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest


SCRIPT = Path("scripts/data_processing/download_vito_mj1.py")


@pytest.fixture(scope="module")
def downloader_module():
    spec = importlib.util.spec_from_file_location("vito_downloader", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def file_server():
    payload = b"VITO local HTTP fixture: resumable download verification."

    class Handler(BaseHTTPRequestHandler):
        requests = []

        def do_GET(self):
            type(self).requests.append(self.headers.get("Range"))
            start = 0
            if self.headers.get("Range"):
                start = int(self.headers["Range"].removeprefix("bytes=").removesuffix("-"))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start}-{len(payload) - 1}/{len(payload)}")
            else:
                self.send_response(200)
            body = payload[start:]
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/fixture.csv", payload, Handler
    finally:
        server.shutdown()
        thread.join()


def test_verify_file_reports_md5_and_sha256_for_valid_file(downloader_module, tmp_path):
    """A corrupt digest implementation must not mark a valid artifact verified."""
    target = tmp_path / "fixture.csv"
    target.write_bytes(b"verified content")

    report = downloader_module.verify_file(
        target, hashlib.md5(b"verified content").hexdigest(), len(b"verified content")
    )

    assert report["valid"] is True
    assert report["actual_md5"] == "b128f382f6091f00bd6e9e8109684083"
    assert report["actual_sha256"] == "034311adcf7e54dc9c9d35f583590b4c865b4b7ffa132b2acf9812c5a509f779"


@pytest.mark.parametrize(
    ("expected_md5", "expected_size", "reason"),
    [
        ("00000000000000000000000000000000", 16, "md5_mismatch"),
        (hashlib.md5(b"verified content").hexdigest(), 15, "size_mismatch"),
    ],
)
def test_verify_file_reports_checksum_or_size_mismatch(
    downloader_module, tmp_path, expected_md5, expected_size, reason
):
    """Removing either integrity check must make this test fail."""
    target = tmp_path / "fixture.csv"
    target.write_bytes(b"verified content")

    report = downloader_module.verify_file(target, expected_md5, expected_size)

    assert report["valid"] is False
    assert reason in report["errors"]


def test_download_file_resumes_a_partial_transfer_atomically(downloader_module, file_server, tmp_path):
    """Ignoring a partial file or skipping atomic rename loses the resumability guarantee."""
    url, payload, handler = file_server
    destination = tmp_path / "fixture.csv"
    part = destination.with_suffix(".csv.part")
    part.write_bytes(payload[:11])

    report = downloader_module.download_file(
        url, destination, hashlib.md5(payload).hexdigest(), len(payload), resume=True
    )

    assert report["valid"] is True
    assert report["resumed"] is True
    assert destination.read_bytes() == payload
    assert not part.exists()
    assert handler.requests == ["bytes=11-"]


def test_download_file_promotes_a_verified_complete_part_without_a_request(
    downloader_module, file_server, tmp_path
):
    """A complete .part must be published directly rather than requesting an invalid next range."""
    url, payload, handler = file_server
    destination = tmp_path / "fixture.csv"
    part = destination.with_suffix(".csv.part")
    part.write_bytes(payload)

    report = downloader_module.download_file(
        url, destination, hashlib.md5(payload).hexdigest(), len(payload), resume=True
    )

    assert report["valid"] is True
    assert destination.read_bytes() == payload
    assert not part.exists()
    assert handler.requests == []


def test_download_file_reuses_an_existing_valid_file_without_a_request(downloader_module, file_server, tmp_path):
    """Removing the reuse check would unnecessarily redownload a verified archive."""
    url, payload, handler = file_server
    destination = tmp_path / "fixture.csv"
    destination.write_bytes(payload)

    report = downloader_module.download_file(
        url, destination, hashlib.md5(payload).hexdigest(), len(payload), resume=True
    )

    assert report["valid"] is True
    assert report["reused"] is True
    assert handler.requests == []


def test_download_file_refuses_to_overwrite_an_invalid_completed_file(downloader_module, file_server, tmp_path):
    """Silently replacing an invalid completed file defeats explicit --force protection."""
    url, payload, _ = file_server
    destination = tmp_path / "fixture.csv"
    destination.write_bytes(b"not the expected artifact")

    with pytest.raises(FileExistsError, match="--force"):
        downloader_module.download_file(
            url, destination, hashlib.md5(payload).hexdigest(), len(payload), resume=True
        )


def test_dry_run_derives_manifest_and_output_paths_from_data_root(tmp_path):
    """A disconnected --data-root must not leave dry-run pointed at repository defaults."""
    data_root = tmp_path / "VITO_MJ1"
    manifest_dir = data_root / "manifests"
    manifest_dir.mkdir(parents=True)
    shutil.copyfile(
        "data/VITO_MJ1/manifests/vito_4tu_2021_source.json",
        manifest_dir / "vito_4tu_2021_source.json",
    )
    shutil.copyfile(
        "data/VITO_MJ1/manifests/schema_v2.json",
        manifest_dir / "schema_v2.json",
    )

    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--data-root", str(data_root), "--dry-run"],
        check=True,
        capture_output=True,
        text=True,
    )

    report = json.loads(completed.stdout)
    expected_dir = data_root / "sources" / "vito_4tu_2021" / "raw"
    assert {Path(entry["path"]).parent for entry in report["files"]} == {expected_dir}
