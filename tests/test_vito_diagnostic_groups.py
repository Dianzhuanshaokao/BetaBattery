"""Reviewed campaign association must never merge or relabel measurements."""
from copy import deepcopy

import pandas as pd
import pytest

from data_ingestion.vito_diagnostic_groups import reviewed_groups


def evidence():
    return dict(cell_id=78, source_sha256='verified-source', group_id='cell_78_2020_10',
                segments=[dict(rpt_id=15, phase='SCU', source_row_start=100, source_row_end=199),
                          dict(rpt_id=16, phase='ECU', source_row_start=200, source_row_end=399)])


def runs():
    return pd.DataFrame([
        dict(rpt_id=15, phase='SCU', source_row_start=100, source_row_end=199),
        dict(rpt_id=16, phase='ECU', source_row_start=200, source_row_end=399)])


def test_only_reviewed_source_is_linked_without_mutating_runs():
    frame = runs(); before = frame.copy(deep=True); record = evidence()
    original = deepcopy(record)
    result = reviewed_groups(frame, 78, 'verified-source', records=[record])
    assert len(result) == 1
    assert result[0]['segments'] == record['segments']
    assert result[0]['label_transfer_allowed'] is False
    assert result[0]['same_state_assumed'] is False
    pd.testing.assert_frame_equal(frame, before)
    assert record == original
    assert reviewed_groups(frame, 91, 'verified-source', records=[record]) == []
    assert reviewed_groups(frame, 78, 'different-source', records=[record]) == []


@pytest.mark.parametrize('change', ['row', 'phase', 'rpt_id', 'missing'])
def test_changed_boundary_on_reviewed_source_is_rejected(change):
    frame = runs()
    if change == 'row': frame.loc[1, 'source_row_start'] = 201
    if change == 'phase': frame.loc[1, 'phase'] = 'ageing'
    if change == 'rpt_id': frame.loc[1, 'rpt_id'] = 17
    if change == 'missing': frame = frame.iloc[:1]
    with pytest.raises(ValueError, match='reviewed diagnostic boundary'):
        reviewed_groups(frame, 78, 'verified-source', records=[evidence()])


def test_compact_projection_preserves_reviewed_links_and_numeric_labels(tmp_path):
    from test_vito_compact_layout import legacy_cell
    from data_ingestion.vito_compact import read_cell
    from data_ingestion.vito_columns import project_tables
    source = tmp_path/'source'; legacy_cell(source)
    tables, meta = read_cell(source)
    tables['summary'].loc[0, ['lli_pct','lam_ne_pct','lam_pe_pct']] = [1.,2.,3.]
    projected, result = project_tables(tables, meta)
    assert result['diagnostic_groups'] == []  # fixture is not a reviewed source
    assert projected['summary'].lli_pct.iloc[0] == 1.
    assert len(projected['summary']) == len(tables['summary'])


def test_reviewed_timestamps_are_not_reinterpreted():
    record = evidence()
    record['segments'][0]['timestamp_start'] = '2020-10-16 07:22:26.915'
    frame = runs()
    frame['source_timestamp_start'] = '2020-10-20 06:40:07.915'
    with pytest.raises(ValueError, match='timestamp changed'):
        reviewed_groups(frame, 78, 'verified-source', records=[record])


def test_publication_manifest_is_limited_to_five_reviewed_pairs():
    import json
    from pathlib import Path
    path = Path(__file__).resolve().parents[1]/'data/VITO_MJ1/manifests/diagnostic_groups.json'
    records = json.loads(path.read_text())['records']
    assert [r['cell_id'] for r in records] == [78,79,82,83,85]
    for record in records:
        assert len(record['source_sha256']) == 64
        assert [s['rpt_id'] for s in record['segments']] == [15,16]
        assert [s['phase'] for s in record['segments']] == ['SCU','ECU']
        assert record['segments'][0]['source_row_end']+1 == record['segments'][1]['source_row_start']
