import pandas as pd

from data_ingestion.vito_columns import project_tables, expand_tables


def test_lean_tables_preserve_values_without_status_or_empty_label_columns(tmp_path):
    from test_vito_compact_layout import legacy_cell
    from data_ingestion.vito_compact import read_cell
    source=tmp_path/'source'
    legacy_cell(source)
    original,meta=read_cell(source)
    lean,meta=project_tables(original,meta)
    assert len(lean['summary'].columns)==10
    assert not any('status' in c or c=='cycle' for c in lean['summary'])
    assert 'lli_pct' not in lean['summary']
    assert len(lean['cccv'].columns)==10
    assert 'quality_status' not in lean['capacity']
    restored=expand_tables(lean,meta)
    for key in ['summary','capacity','cccv','dcir','coverage']:
        pd.testing.assert_frame_equal(restored[key].reset_index(drop=True),original[key].reset_index(drop=True),check_dtype=False)


def test_successful_labels_are_not_discarded_or_recomputed(tmp_path):
    from test_vito_compact_layout import legacy_cell
    from data_ingestion.vito_compact import read_cell
    source=tmp_path/'source'
    legacy_cell(source)
    original,meta=read_cell(source)
    original['summary'].loc[0,['lli_pct','lam_ne_pct','lam_pe_pct']]=[1.,2.,3.]
    lean,meta=project_tables(original,meta)
    assert len(lean['summary'].columns)==13
    assert expand_tables(lean,meta)['summary'].lli_pct.iloc[0]==1.


def test_inplace_refinement_preserves_trace_and_has_recoverable_backup(tmp_path):
    from test_vito_compact_layout import legacy_cell
    import json
    from data_ingestion.vito_compact import compact_cell,COMPACT_FILES,read_cell,TABLES
    from scripts.data_processing.refine_vito_columns import refine_cell
    src=tmp_path/'legacy'; legacy_cell(src)
    cell=tmp_path/'cleaned/cell_78'; compact_cell(src,cell)
    tables,meta=read_cell(cell)
    meta.pop('columns_layout')
    for key,name in TABLES.items(): tables[key].to_csv(cell/name,index=False)
    (cell/'metadata.json').write_text(json.dumps(meta))
    original=(cell/'traces.csv').read_bytes()
    refine_cell(cell,tmp_path/'backup')
    assert (tmp_path/'backup/cell_78/summary.csv').exists()
    assert (cell/'traces.csv').read_bytes()==original
    assert set(p.name for p in cell.iterdir())==set(COMPACT_FILES)
    assert len(pd.read_csv(cell/'summary.csv').columns)==10
    assert refine_cell(cell,tmp_path/'backup')=='already_lean'
