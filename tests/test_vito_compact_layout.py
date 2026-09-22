import json
from pathlib import Path

import pandas as pd
import pytest

from data_ingestion.vito_compact import COMPACT_FILES, compact_cell, read_cell


def legacy_cell(root):
    from test_vito_rpt_rebuild import cccv_fixture
    from data_ingestion.vito_rpt import reconstruct, summarize_runs
    raw = cccv_fixture()
    out = reconstruct(summarize_runs(raw), family='cycling', cell_id=78)
    root.mkdir()
    names = dict(summary='summary.csv', measurements='measurements.csv', capacity='capacity_measurements.csv',
                 cccv='cccv_capacity_measurements.csv', dcir='dcir_measurements.csv', coverage='rpt_coverage.csv',
                 dva='dva_measurements.csv', sbi='sbi_candidates.csv')
    for key, name in names.items():
        out[key].to_csv(root/name, index=False)
    m = out['measurements']
    rows = []
    for _, measurement in m.iterrows():
        f = raw[raw.source_row.between(measurement.source_row_start, measurement.source_row_end)].copy()
        f['measurement_id'] = measurement.measurement_id
        f['rpt_id'] = measurement.rpt_id
        f['phase'] = measurement.phase
        f['measurement_role'] = measurement.measurement_role
        rows.append(f)
    traces = pd.concat(rows)
    for name, mask in [('rpt_traces', traces.rpt_id.notna()), ('ageing_traces', traces.phase.eq('ageing')),
                       ('initialization_traces', traces.phase.eq('initialization'))]:
        traces[mask].to_csv(root/(name+'.csv'), index=False)
    for name, obj in [('protocol.json', {'family': 'cycling'}), ('preprocessing_manifest.json', {'source_sha256': 'abc'}),
                      ('coverage_audit.json', out['audit'])]:
        (root/name).write_text(json.dumps(obj))
    from io import StringIO
    return {key: pd.read_csv(root/name) for key, name in names.items()}, pd.read_csv(StringIO(traces.to_csv(index=False)))


def test_compaction_is_lossless_and_has_only_eight_files(tmp_path):
    src, dest = tmp_path/'legacy', tmp_path/'cell_78'
    old, traces = legacy_cell(src)
    compact_cell(src, dest)
    assert set(p.name for p in dest.iterdir()) == set(COMPACT_FILES)
    pd.testing.assert_frame_equal(pd.read_csv(dest/'traces.csv'), traces.reset_index(drop=True), check_dtype=False)
    restored, meta = read_cell(dest)
    for key in ['summary', 'measurements', 'capacity', 'cccv', 'dcir', 'coverage', 'dva', 'sbi']:
        pd.testing.assert_frame_equal(restored[key], old[key].reset_index(drop=True), check_dtype=False)
    assert meta['preprocessing']['source_sha256'] == 'abc'
    from data_ingestion.vito_compact import measurement_curves
    ids = restored['dva'].measurement_id.tolist()
    curves = measurement_curves(dest, ids)
    assert set(curves) == set(ids)
    assert curves[ids[0]].measurement_id.eq(ids[0]).all()
    assert curves[ids[0]].time_s.iloc[0] == 0
    with pytest.raises(FileExistsError):
        compact_cell(src, dest)


def test_compaction_rejects_missing_rows_without_publication(tmp_path):
    src, dest = tmp_path/'legacy', tmp_path/'cell_78'
    legacy_cell(src)
    path = src/'rpt_traces.csv'
    frame = pd.read_csv(path)
    frame.iloc[:-1].to_csv(path, index=False)
    with pytest.raises(ValueError, match='trace'):
        compact_cell(src, dest)
    assert not dest.exists()


def test_default_rebuild_publishes_compact_and_audits_unified_traces(tmp_path):
    import hashlib
    from test_vito_rpt_rebuild import cccv_fixture
    from scripts.data_processing.rebuild_vito_rpt import rebuild, RENAME
    from data_ingestion.vito_rpt_audit import audit_cell
    raw = cccv_fixture()
    raw['source_timestamp'] = pd.to_datetime(raw.timestamp_s, unit='s').astype(str)
    path = tmp_path/'raw'/'fixture.csv'
    path.parent.mkdir()
    raw.drop(columns=['timestamp_s', 'source_row']).rename(columns={v:k for k,v in RENAME.items()}).to_csv(path,index=False)
    data = path.read_bytes()
    entry = dict(name=path.name, cell_id=78, temperature_k=298.15, protocol_family='cycling',
                 size_bytes=len(data), md5=hashlib.md5(data).hexdigest())
    report = dict(actual_sha256=hashlib.sha256(data).hexdigest())
    dest = tmp_path/'cleaned'/'cell_78'
    rebuild(entry, tmp_path, dest, report, False)
    assert {p.name for p in dest.iterdir()} == set(COMPACT_FILES)
    assert audit_cell(dest)['reconstruction_passed']
    second = tmp_path/'rerun'/'cell_78'
    rebuild(entry, tmp_path, second, report, False, inventory=dest, reuse_traces=True)
    assert audit_cell(second)['reconstruction_passed']


def test_sbi_export_is_an_external_id_view_not_cleaned_clutter(tmp_path, monkeypatch):
    import sys
    import numpy as np
    from scripts.data_processing import export_vito_observations as exporter
    source, target = tmp_path/'legacy', tmp_path/'data/cleaned/cell_78'
    legacy_cell(source)
    compact_cell(source, target)
    external = tmp_path/'results'
    monkeypatch.setattr(sys,'argv',[exporter.__file__,'--data-root',str(tmp_path/'data'),'--output-dir',str(external)])
    assert exporter.main() == 0
    assert set(p.name for p in target.iterdir()) == set(COMPACT_FILES)
    assert np.load(external/'cell_78/observation_100.npy').shape == (1,100)
    assert pd.read_csv(external/'cell_78/inference_curve.csv').step_index.eq(19).all()
    monkeypatch.setattr(sys,'argv',[exporter.__file__,'--data-root',str(tmp_path/'data'),'--output-dir',str(target.parent)])
    with pytest.raises(ValueError, match='must not'):
        exporter.main()
