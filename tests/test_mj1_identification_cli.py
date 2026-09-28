import json

import numpy as np
import pytest

from calibration.mj1_identification import PreparedInput
from scripts import identify_mj1 as cli


def setup_input(tmp_path, monkeypatch, reported_cell=78):
    data = tmp_path / "data"
    manifests = data / "manifests"
    manifests.mkdir(parents=True)
    (manifests / "sbi_mj1_model_provenance.json").write_text("{}")
    output = tmp_path / "results"
    prepared = PreparedInput(
        np.zeros((1, 100), np.float32),
        np.ones((1, 100), np.float32),
        {"cell_id": reported_cell, "posterior_ready": False},
    )
    monkeypatch.setattr(cli, "prepare_input", lambda *args: prepared)
    monkeypatch.setattr(
        "sys.argv",
        [
            "identify_mj1",
            "prepare-input",
            "--cell-id",
            "78",
            "--data-root",
            str(data),
            "--output-dir",
            str(output),
        ],
    )
    return data, output


def test_cli_publishes_separate_inputs_and_refuses_overwrite(tmp_path, monkeypatch):
    _, output = setup_input(tmp_path, monkeypatch)
    cli.main()
    target = output / "cell_78"
    assert {p.name for p in target.iterdir()} == {
        "observation_100.npy",
        "blind_observation_100.npy",
        "report.json",
    }
    assert json.loads((target / "report.json").read_text())["posterior_ready"] is False
    assert np.load(target / "blind_observation_100.npy").dtype == np.float32
    with pytest.raises(FileExistsError):
        cli.main()


def test_cli_rejects_wrong_cell_before_publishing(tmp_path, monkeypatch):
    _, output = setup_input(tmp_path, monkeypatch, reported_cell=79)
    with pytest.raises(ValueError, match="cell identity"):
        cli.main()
    assert not output.exists()


def test_cli_rejects_writing_under_data(tmp_path, monkeypatch):
    data, _ = setup_input(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "sys.argv",
        [
            "identify_mj1",
            "inspect-model",
            "--data-root",
            str(data),
            "--output-dir",
            str(data / "cleaned"),
        ],
    )
    with pytest.raises(ValueError, match="inside data"):
        cli.main()


def test_cli_failure_leaves_no_partial_artifact(tmp_path, monkeypatch):
    _, output = setup_input(tmp_path, monkeypatch)

    def fail(*args):
        raise OSError("simulated write failure")

    monkeypatch.setattr(cli.np, "save", fail)
    with pytest.raises(OSError, match="simulated"):
        cli.main()
    assert not list(output.iterdir())
