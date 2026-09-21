"""Lossless storage layout: one trace table, ID-based derived views, no versions."""
import csv
import errno
import json
import shutil
from contextlib import ExitStack
from pathlib import Path

import pandas as pd

TABLES = dict(summary='summary.csv', measurements='measurements.csv', capacity='capacity_measurements.csv',
              cccv='cccv_capacity_measurements.csv', dcir='dcir_measurements.csv', coverage='rpt_coverage.csv')
COMPACT_FILES = (*TABLES.values(), 'traces.csv', 'metadata.json')


def link_or_copy(source, destination):
    try:
        destination.hardlink_to(source)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.copy2(source, destination)


def read_cell(directory):
    directory = Path(directory)
    tables = {key: pd.read_csv(directory/name) for key, name in TABLES.items()}
    if (directory/'metadata.json').exists():
        meta = json.loads((directory/'metadata.json').read_text())
        if meta.get('columns_layout') == 'lean':
            from data_ingestion.vito_columns import expand_tables
            tables = expand_tables(tables, meta)
        ids = meta['selections']['dva_measurement_ids']
        tables['dva'] = tables['capacity'][tables['capacity'].measurement_id.isin(ids)].reset_index(drop=True)
        tables['sbi'] = tables['capacity'].merge(pd.DataFrame(meta['selections']['sbi']), on='measurement_id', validate='one_to_one', sort=False)
    else:
        # Migration/regression reader only. New writers publish the compact layout.
        meta = {key: json.loads((directory/name).read_text()) for key, name in
                [('protocol', 'protocol.json'), ('preprocessing', 'preprocessing_manifest.json'), ('audit', 'coverage_audit.json')]}
        tables['dva'] = pd.read_csv(directory/'dva_measurements.csv')
        tables['sbi'] = pd.read_csv(directory/'sbi_candidates.csv')
    return tables, meta


def merge_traces(source, destination, measurements):
    """Restore exact source order from three disjoint, ordered trace partitions."""
    files = {'rpt': 'rpt_traces.csv', 'ageing': 'ageing_traces.csv', 'initialization': 'initialization_traces.csv'}
    with ExitStack() as stack:
        readers = {k: csv.reader(stack.enter_context((source/name).open(newline=''))) for k, name in files.items()}
        headers = [next(r) for r in readers.values()]
        if any(h != headers[0] for h in headers):
            raise ValueError('trace headers do not match')
        header = headers[0]
        row_index, measurement_index, phase_index = map(header.index, ['source_row', 'measurement_id', 'phase'])
        output = stack.enter_context(destination.open('w', newline=''))
        writer = csv.writer(output, lineterminator='\n')
        writer.writerow(header)
        count = 0
        for run in measurements.itertuples(index=False):
            if run.source_row_start != count or run.row_count != run.source_row_end-run.source_row_start+1:
                raise ValueError('trace measurement coverage is not contiguous')
            key = run.phase if run.phase in ('ageing', 'initialization') else 'rpt'
            for expected_row in range(int(run.source_row_start), int(run.source_row_end)+1):
                row = next(readers[key], None)
                if (row is None or int(row[row_index]) != expected_row or
                        int(row[measurement_index]) != run.measurement_id or row[phase_index] != run.phase):
                    raise ValueError(f'trace row missing, duplicate or wrong owner at {expected_row}')
                writer.writerow(row)
                count += 1
        if any(next(reader, None) is not None for reader in readers.values()):
            raise ValueError('extra trace rows outside measurement coverage')
    return count


def compact_cell(source, destination):
    """Publish one canonical cell atomically. Source artifacts remain untouched."""
    source, destination = Path(source), Path(destination)
    stage = destination.with_suffix('.partial')
    if destination.exists() or stage.exists():
        raise FileExistsError(f'refusing to overwrite {destination} or its staging directory')
    tables, meta = read_cell(source)
    stage.mkdir(parents=True)
    if (source/'traces.csv').exists():
        link_or_copy(source/'traces.csv', stage/'traces.csv')
        count = int(tables['measurements'].row_count.sum())
    else:
        count = merge_traces(source, stage/'traces.csv', tables['measurements'])
    meta['layout'] = 'compact'
    meta['selections'] = dict(
        dva_measurement_ids=tables['dva'].measurement_id.astype(int).tolist(),
        sbi=tables['sbi'][['measurement_id', 'sbi_status', 'posterior_authorized']].to_dict('records'))
    meta['audit']['raw_row_count'] = count
    meta['audit']['trace_export_status'] = 'complete'
    # A historical path is not a dependency of the current dataset.
    meta['audit'].pop('trace_reuse_source', None)
    from data_ingestion.vito_columns import project_tables
    projected, meta = project_tables(tables, meta)
    for key,name in TABLES.items():
        projected[key].to_csv(stage/name,index=False)
    (stage/'metadata.json').write_text(json.dumps(meta, indent=2, allow_nan=False)+'\n')
    stage.rename(destination)
    return count


def measurement_curves(directory, measurement_ids):
    """Read ID-based views of the one trace table; no derived files are written."""
    directory = Path(directory)
    ids = list(dict.fromkeys(int(x) for x in measurement_ids))
    measurements = pd.read_csv(directory/'measurements.csv').set_index('measurement_id')
    if not set(ids) <= set(measurements.index):
        raise ValueError('unknown measurement ID')
    selected = []
    for chunk in pd.read_csv(directory/'traces.csv', chunksize=250000):
        selected.append(chunk[chunk.measurement_id.isin(ids)])
    frame = pd.concat(selected, ignore_index=True)
    result = {}
    for mid in ids:
        curve = frame[frame.measurement_id.eq(mid)].copy().reset_index(drop=True)
        if len(curve) != measurements.loc[mid, 'row_count']:
            raise ValueError('incomplete measurement trace')
        curve['time_s'] = curve.timestamp_s-curve.timestamp_s.iloc[0]
        result[mid] = curve
    return result
