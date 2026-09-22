import sys
from pathlib import Path

import pytest

from data.VITO_MJ1 import process_vito_4tu
from scripts.data_processing import audit_vito_mj1_layout
from scripts.data_processing import download_vito_mj1
from scripts.data_processing import export_vito_observations


@pytest.mark.parametrize(
    "module",
    [download_vito_mj1, audit_vito_mj1_layout, export_vito_observations, process_vito_4tu],
)
def test_vito_cli_defaults_to_canonical_data_root(monkeypatch, module):
    monkeypatch.setattr(sys, "argv", [module.__file__])

    args = module._parse_args()

    expected = Path(__file__).resolve().parents[1] / "data" / "VITO_MJ1"
    assert args.data_root == expected


def test_compatibility_cleaner_cli_delegates_to_canonical_writer(tmp_path, monkeypatch):
    import json
    from scripts.data_processing import rebuild_vito_rpt
    root = tmp_path
    (root/'manifests').mkdir()
    entry = dict(name='cell.csv', cell_id=78)
    (root/'manifests/verification_report.json').write_text(json.dumps({'files':[{'path':'cell.csv'}]}))
    monkeypatch.setattr(process_vito_4tu, 'load_source_manifest', lambda _: {'files':[entry]})
    calls = []
    monkeypatch.setattr(rebuild_vito_rpt, 'rebuild', lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(sys,'argv',[process_vito_4tu.__file__,'--data-root',str(root)])
    process_vito_4tu.main()
    assert calls[0][2] == root/'cleaned/cell_78'
