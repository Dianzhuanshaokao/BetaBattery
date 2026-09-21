#!/usr/bin/env python
"""Rebuild VITO raw/ into the eight-file cleaned/cell_<id>/ layout.

All phases share traces.csv; DVA/SBI selections are ID-based views. Existing
cells are never silently overwritten or duplicated into version directories.
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from data_ingestion.vito_rpt import reconstruct, summarize_chunks
from data_ingestion.vito_compact import compact_cell, read_cell, link_or_copy

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RENAME = {'Unnamed: 0': 'source_timestamp', 'Step': 'step_index',
          'Total_Time_Seconds': 'recorded_time_s', 'Voltage_V': 'voltage_v',
          'Current_A': 'current_a', 'Charge_Capacity_Ah': 'charge_capacity_ah',
          'Discharge_Capacity_Ah': 'discharge_capacity_ah',
          'Charge_Capacity_Wh': 'charge_energy_wh', 'Discharge_Capacity_Wh': 'discharge_energy_wh'}


def chunks(path, size=250000):
    offset = 0
    for raw in pd.read_csv(path, chunksize=size):
        f = raw.rename(columns=RENAME)
        dates = pd.to_datetime(f.source_timestamp, format='mixed', errors='raise')
        f['timestamp_s'] = dates.astype('datetime64[ns]').astype('int64') / 1e9
        f['source_row'] = np.arange(offset, offset + len(f))
        offset += len(f)
        yield f


def verify(path, entry, report):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open('rb') as handle:
        for buf in iter(lambda: handle.read(8*1024*1024), b''):
            sha.update(buf)
            md5.update(buf)
    expected_sha = report['actual_sha256']
    if (path.stat().st_size != entry['size_bytes'] or md5.hexdigest() != entry['md5']
            or sha.hexdigest() != expected_sha):
        raise ValueError(f'source checksum mismatch: {path.name}')
    return sha.hexdigest()


def _rebuild_detailed(entry, root, target, report, inventory_only, inventory=None, reuse_traces=False):
    path = root / 'raw' / entry['name']
    if target.exists() or target.with_suffix('.partial').exists():
        raise FileExistsError(f'refusing to overwrite {target} or its partial staging directory')
    sha = verify(path, entry, report)
    stage = target.with_suffix('.partial')
    stage.mkdir(parents=True)
    family = ('driving_70_90' if 'SOC70-90' in path.name else 'driving_10_90') if entry['protocol_family'] == 'driving' else entry['protocol_family']
    if inventory is not None:
        old_tables, old_metadata = read_cell(inventory)
        provenance = old_metadata['preprocessing']
        if provenance['source_sha256'] != sha:
            raise ValueError('inventory source hash mismatch')
        runs = old_tables['measurements']
    else:
        runs = summarize_chunks(chunks(path))
    out = reconstruct(runs, family=family, cell_id=entry['cell_id'])
    names = dict(measurements='measurements.csv', summary='summary.csv', capacity='capacity_measurements.csv',
                 dcir='dcir_measurements.csv', dva='dva_measurements.csv', sbi='sbi_candidates.csv',
                 coverage='rpt_coverage.csv', cccv='cccv_capacity_measurements.csv')
    for key, name in names.items():
        out[key].to_csv(stage / name, index=False)
    audit = out['audit']
    if reuse_traces:
        if inventory is None or inventory_only:
            raise ValueError('reuse_traces requires a full inventory and trace export')
        old_audit = old_metadata['audit']
        if old_audit['trace_export_status'] != 'complete':
            raise ValueError('cannot reuse incomplete trace exports')
        identity = ['source_row_start', 'source_row_end', 'step_index', 'phase', 'rpt_id', 'measurement_role']
        pd.testing.assert_frame_equal(runs[identity], out['measurements'][identity], check_dtype=False)
        old_dva = old_tables['dva']
        if old_dva.measurement_id.tolist() != out['dva'].measurement_id.tolist():
            raise ValueError('DVA selection changed; full trace export required')
        trace_names = ('traces.csv',) if (inventory/'traces.csv').exists() else ('rpt_traces.csv', 'ageing_traces.csv', 'initialization_traces.csv', 'dva_input_curves.csv')
        for name in trace_names:
            link_or_copy(inventory/name, stage/name)
        audit['trace_row_counts'] = old_audit['trace_row_counts']
        audit['trace_reuse_source'] = str(inventory)
    elif not inventory_only:
        m = out['measurements']
        counts = dict(rpt_traces=0, ageing_traces=0, initialization_traces=0, dva_input_curves=0)
        dva_ids = out['dva'].measurement_id.to_numpy() if len(out['dva']) else []
        for f in chunks(path):
            ids = np.searchsorted(m.source_row_end.to_numpy(), f.source_row.to_numpy())
            f['measurement_id'] = ids
            f['rpt_id'] = m.rpt_id.to_numpy()[ids]
            f['phase'] = m.phase.to_numpy()[ids]
            f['measurement_role'] = m.measurement_role.to_numpy()[ids]
            for name, mask in [('rpt_traces', f.rpt_id.notna()), ('ageing_traces', f.phase.eq('ageing')),
                               ('initialization_traces', f.phase.eq('initialization')),
                               ('dva_input_curves', f.measurement_id.isin(dva_ids))]:
                f.loc[mask].to_csv(stage / (name + '.csv'), mode='a', index=False,
                                   header=not (stage / (name + '.csv')).exists())
                counts[name] += int(mask.sum())
        if sum(counts[x] for x in ('rpt_traces', 'ageing_traces', 'initialization_traces')) != audit['raw_row_count']:
            raise ValueError('trace partition does not cover source')
        audit['trace_row_counts'] = counts
    audit['trace_export_status'] = 'not_requested_inventory_only' if inventory_only else 'complete'
    metadata = dict(version='cccv', source_file=path.name, source_sha256=sha,
                    source_size_bytes=path.stat().st_size, current_sign='charge_positive',
                    timestamp_timezone='not_specified_by_source', physical_cycle_status='not_available_from_source',
                    lli_lam_status='requires_dva', lli_lam_source='not_available_from_raw',
                    dva_status='requires_dva', sbi_status='training_protocol_unverified',
                    temperature_source='ambient_protocol_not_measured_cell_temperature',
                    capacity_baseline='first_observed_valid_nominal_1c_cccv_not_proven_bol',
                    capacity_boundary='CC+CV', sbi_capacity_boundary='CC_only',
                    extraction_code_sha256=hashlib.sha256((PROJECT_ROOT/'src/data_ingestion/vito_rpt.py').read_bytes()).hexdigest(),
                    resistance_selection='first_valid_discharge_pulse_SOC_unverified_not_SOC_independent')
    protocol = dict(family=family, ambient_temperature_k=entry['temperature_k'],
                    dataset_doi='10.4121/13739296.v1',
                    reference='https://everlasting-project.eu/wp-content/uploads/2020/03/EVERLASTING_D2.3_final_20200228.pdf',
                    reference_section='2.1', step_mapping_status='empirical_variant_requires_full_sequence_review',
                    dynamic_sbi_allowed=False, physical_cycle_available=False)
    for name, obj in [('coverage_audit.json', audit), ('preprocessing_manifest.json', metadata), ('protocol.json', protocol)]:
        (stage / name).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    stage.rename(target)
    print(json.dumps(dict(cell=entry['cell_id'], output=str(target), **audit)), flush=True)


def rebuild(entry, root, target, report, inventory_only=False, inventory=None, reuse_traces=False):
    if inventory_only:
        raise ValueError('inventory-only file exports removed; use the read-only audit')
    if target.exists() or target.with_suffix('.partial').exists():
        raise FileExistsError(f'refusing to overwrite {target}')
    scratch = PROJECT_ROOT/'scratch'
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='vito-processing-', dir=scratch) as temporary:
        staged = Path(temporary)/'cell'
        _rebuild_detailed(entry, root, staged, report, False, inventory, reuse_traces)
        rows = compact_cell(staged, target)
    print(json.dumps(dict(cell=entry['cell_id'], output=str(target), rows=rows)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=PROJECT_ROOT / 'data/VITO_MJ1')
    p.add_argument('--config', type=Path, help='Source manifest (default: data-root/manifests/vito_4tu_2021_source.json)')
    p.add_argument('--output-dir', type=Path, help='Defaults to data-root/cleaned')
    p.add_argument('--cells', type=int, nargs='+')
    p.add_argument('--inventory-dir', type=Path, help='Reuse source-hash-matched run reductions; recompute all diagnostics')
    p.add_argument('--reuse-traces', action='store_true', help='Hard-link immutable full traces only if all row ownership and DVA selections match')
    args = p.parse_args()
    args.output_dir = args.output_dir or args.data_root/'cleaned'
    manifest = json.loads((args.config or args.data_root / 'manifests/vito_4tu_2021_source.json').read_text())
    report = json.loads((args.data_root / 'manifests/verification_report.json').read_text())
    reports = {Path(x['path']).name: x for x in report['files']}
    for entry in manifest['files']:
        if args.cells is None or entry['cell_id'] in args.cells:
            rebuild(entry, args.data_root, args.output_dir / f"cell_{entry['cell_id']}",
                    reports[entry['name']], False,
                    inventory=args.inventory_dir / f"cell_{entry['cell_id']}" if args.inventory_dir else None,
                    reuse_traces=args.reuse_traces)


if __name__ == '__main__':
    main()
