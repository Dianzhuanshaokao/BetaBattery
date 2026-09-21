"""Independent linked-artifact checks; missing source tests are not invented."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from data_ingestion.vito_compact import COMPACT_FILES, read_cell


def audit_cell(directory):
    d = Path(directory)
    tables, bundle = read_cell(d)
    m, s, c = tables['measurements'], tables['summary'], tables['capacity']
    totals, sbi, pulses, coverage = tables['cccv'], tables['sbi'], tables['dcir'], tables['coverage']
    meta = bundle['preprocessing']
    compact = (d/'metadata.json').exists()
    errors = []
    def check(condition, name):
        if not bool(condition):
            errors.append(name)
    if compact:
        check(set(p.name for p in d.iterdir()) == set(COMPACT_FILES), 'unexpected_or_missing_files')
        if bundle.get('columns_layout') == 'lean':
            from data_ingestion.vito_columns import COLUMNS, LABELS
            from data_ingestion.vito_compact import TABLES
            for key,columns in COLUMNS.items():
                actual=set(pd.read_csv(d/TABLES[key],nrows=0).columns)
                allowed=set(columns+LABELS) if key=='summary' else set(columns)
                check(set(columns)<=actual<=allowed, f'{key}_redundant_or_missing_columns')
    check(m.measurement_id.is_unique, 'duplicate_measurement_ids')
    check(m.source_row_start.iloc[0] == 0 and np.array_equal(
        m.source_row_start.iloc[1:].to_numpy(), m.source_row_end.iloc[:-1].to_numpy()+1), 'source_row_gaps')
    check((m.row_count == m.source_row_end-m.source_row_start+1).all(), 'run_row_count_mismatch')
    check(s.cycle.isna().all(), 'fabricated_physical_cycle')
    labels=s[['lli_pct', 'lam_ne_pct', 'lam_pe_pct']]
    dva=bundle.get('dva',{})
    if labels.notna().any().any() or dva.get('publication_authorized'):
        check(dva.get('publication_authorized') is True, 'unapproved_dva_labels')
        check(((labels.notna().sum(axis=1)==0)|(labels.notna().sum(axis=1)==3)).all(), 'partial_dva_label_triplet')
        approved=dva.get('published_records',[])
        approved_rpts=[r['rpt_id'] for r in approved]
        check(len(approved_rpts)==len(set(approved_rpts)) and
              set(approved_rpts)==set(s.loc[labels.notna().any(axis=1),'rpt_id']), 'dva_published_rpt_set')
        for record in approved:
            rows=s.loc[s.rpt_id.eq(record['rpt_id']),['lli_pct','lam_ne_pct','lam_pe_pct']]
            values=np.asarray(record['values'],float)
            check(len(rows)==1 and values.shape==(3,) and np.isfinite(values).all() and
                  np.allclose(rows.to_numpy(float),values,rtol=1e-10,atol=1e-9), 'dva_published_values')
            owner=m[m.measurement_id.eq(record['measurement_id'])]
            check(len(owner)==1 and owner.rpt_id.iloc[0]==record['rpt_id'] and
                  record['measurement_id'] in bundle['selections']['dva_measurement_ids'], 'dva_published_source')
    check(s.rpt_id.is_unique and set(m.rpt_id.dropna()) == set(s.rpt_id), 'rpt_linkage')
    check(meta['sbi_status'] == 'training_protocol_unverified', 'unverified_sbi_authorized')
    check(meta['capacity_boundary'] == 'CC+CV' and s.capacity_boundary.eq('CC+CV').all(), 'main_capacity_boundary')
    check(c.capacity_boundary.eq('CC').all() and sbi.capacity_boundary.eq('CC').all(), 'sbi_cc_boundary')
    check(not sbi.posterior_authorized.any(), 'sbi_posterior_authorized')
    check(sbi.measurement_id.tolist() == c.measurement_id.tolist() and
          np.array_equal(sbi.source_row_end, c.source_row_end), 'sbi_non_cc_rows')
    for table in (c, pulses):
        check(table.measurement_id.isin(m.measurement_id).all(), 'diagnostic_linkage')
        check(table.loc[table.quality_status.ne('valid'), 'rejection_reason'].notna().all(), 'missing_rejection_reason')
    good = c[c.quality_status.eq('valid')]
    check(good.capacity_ah.between(0, 3.8, inclusive='right').all(), 'capacity_range')
    check(np.allclose(good.capacity_ah, good.capacity_end_ah-good.capacity_start_ah), 'capacity_formula')
    check(np.allclose(good.soh_protocol_pct, good.capacity_ah/good.reference_capacity_ah*100), 'soh_formula')
    valid_totals = totals[totals.quality_status.eq('valid')]
    check(totals.loc[totals.quality_status.ne('valid'), 'capacity_ah'].isna().all(), 'invalid_cccv_backfilled')
    check(totals.loc[totals.quality_status.ne('valid'), 'rejection_reason'].notna().all(), 'missing_cccv_rejection')
    for _, event in valid_totals.iterrows():
        ids = [event.cc_measurement_id, event.cv_measurement_id, event.completion_rest_measurement_id]
        if not all(np.isfinite(i) and int(i) == i and 0 <= i < len(m) for i in ids):
            errors.append('invalid_cccv_measurement_ids')
            continue
        cc, cv, rest = [m.iloc[int(i)] for i in ids]
        check(ids[1] == ids[0]+1 and ids[2] == ids[1]+1, 'cccv_nonadjacent_measurements')
        check(pd.notna(cc.rpt_id) and cc.rpt_id == cv.rpt_id == rest.rpt_id == event.rpt_id, 'cccv_cross_rpt')
        check(event.source_row_start == cc.source_row_start and event.source_row_end == cv.source_row_end, 'cccv_source_bounds')
        check(event.row_count == event.source_row_end-event.source_row_start+1 and
              np.isclose(event.timestamp_end_s, cv.timestamp_end_s, rtol=0, atol=1e-6) and
              np.isclose(event.duration_s, cv.timestamp_end_s-cc.timestamp_start_s, rtol=0, atol=1e-6),
              'cccv_envelope_time_rows')
        check(np.allclose([event.voltage_end_v, event.current_end_a], [cv.voltage_end_v, cv.current_end_a]),
              'cccv_envelope_endpoint')
        check(cv.step_index == cc.step_index+1 and cv.measurement_role == 'cv' and abs(rest.current_median_a) <= .01,
              'cccv_protocol_linkage')
        check(np.allclose([event.capacity_start_ah, event.capacity_end_ah], [cc.capacity_start_ah, cv.capacity_end_ah]), 'cccv_counter_endpoints')
        check(np.isclose(event.capacity_ah, cv.capacity_end_ah-cc.capacity_start_ah), 'cccv_capacity_formula')
        check(np.isclose(event.capacity_cc_ah, cc.capacity_end_ah-cc.capacity_start_ah), 'cc_capacity_formula')
        check(np.isclose(event.transition_increment_ah, cv.capacity_start_ah-cc.capacity_end_ah), 'cccv_transition_formula')
        check(np.isclose(event.capacity_ah, event.capacity_cc_ah+event.capacity_cv_increment_ah), 'cccv_increment_decomposition')
        check(not cv.counter_reset and event.transition_increment_ah >= -1e-5 and 0 < event.capacity_ah <= 3.8,
              'cccv_counter_quality')
    nominal_totals = valid_totals[valid_totals.measurement_role.eq('nominal_capacity')].sort_values('source_row_start')
    first_totals = nominal_totals.groupby('rpt_id', sort=False).first()
    nominal_cc = good[good.measurement_role.eq('nominal_capacity')].sort_values('source_row_start')
    first_cc = nominal_cc.groupby('rpt_id', sort=False).first()
    for _, row in s.iterrows():
        expected = first_totals.loc[row.rpt_id] if row.rpt_id in first_totals.index else None
        expected_cc = first_cc.loc[row.rpt_id] if row.rpt_id in first_cc.index else None
        values = [expected.capacity_ah, expected.cc_measurement_id, expected.cv_measurement_id] if expected is not None else [np.nan]*3
        check(np.allclose([row.capacity_ah, row.capacity_measurement_id, row.capacity_cv_measurement_id], values, equal_nan=True), 'summary_cccv_selection')
        check(np.isclose(row.capacity_cc_ah, expected_cc.capacity_ah if expected_cc is not None else np.nan, equal_nan=True), 'summary_cc_selection')
    reference = s.capacity_ah.dropna().iloc[0] if s.capacity_ah.notna().any() else np.nan
    cc_reference = s.capacity_cc_ah.dropna().iloc[0] if s.capacity_cc_ah.notna().any() else np.nan
    check(np.allclose(s.reference_capacity_ah, reference, equal_nan=True), 'cccv_reference')
    check(np.allclose(s.soh_pct, s.capacity_ah/reference*100, equal_nan=True), 'summary_cccv_soh')
    check(np.allclose(s.soh_cc_pct, s.capacity_cc_ah/cc_reference*100, equal_nan=True), 'summary_cc_soh')
    valid_pulses = pulses[pulses.quality_status.eq('valid')]
    check(np.allclose(valid_pulses.resistance_ohm, valid_pulses.delta_voltage_v/valid_pulses.delta_current_a), 'dcir_formula')
    check(valid_pulses.pulse_duration_s.between(29, 31).all(), 'dcir_duration')
    chosen = s.dva_measurement_id.dropna().astype(int)
    first = good[good.measurement_role.eq('c20_capacity')].groupby('rpt_id', sort=False).first()
    check(set(chosen) == set(first.measurement_id), 'dva_not_first_valid_c20')
    expected_dva = int(m.loc[m.measurement_id.isin(chosen), 'row_count'].sum())
    counts = dict(rpt=0, ageing=0, initialization=0, dva_input_curves=0)
    partitions = [('all', 'all')] if compact else [('rpt', None), ('ageing', 'ageing'), ('initialization', 'initialization'), ('dva_input_curves', 'dva')]
    for stem, phase in partitions:
        path = d/'traces.csv' if compact else d / (stem+'.csv' if phase == 'dva' else stem+'_traces.csv')
        count, last = 0, -1
        for f in pd.read_csv(path, usecols=['source_row', 'measurement_id', 'rpt_id', 'phase', 'current_a', 'voltage_v', 'discharge_capacity_ah'], chunksize=250000):
            if f.empty:
                continue
            rows = f.source_row.to_numpy()
            check(rows[0] > last and (np.diff(rows) > 0).all(), f'{stem}_duplicate_or_unsorted_rows')
            last = rows[-1]
            ids = np.searchsorted(m.source_row_end.to_numpy(), rows)
            if (ids >= len(m)).any():
                errors.append(f'{stem}_out_of_range_rows')
                continue
            owners = m.iloc[ids]
            check(np.array_equal(ids, f.measurement_id.to_numpy()), f'{stem}_measurement_owner')
            check(np.allclose(owners.rpt_id, f.rpt_id, equal_nan=True), f'{stem}_rpt_owner')
            check((owners.source_row_start.to_numpy() <= rows).all(), f'{stem}_outside_run')
            for edge, mappings in [('start', [('voltage_v', 'voltage_start_v'), ('discharge_capacity_ah', 'capacity_start_ah')]),
                                   ('end', [('voltage_v', 'voltage_end_v'), ('current_a', 'current_end_a'), ('discharge_capacity_ah', 'capacity_end_ah')])]:
                mask = owners['source_row_'+edge].to_numpy() == rows
                for source_col, reduced_col in mappings:
                    check(np.allclose(f[source_col].to_numpy()[mask], owners[reduced_col].to_numpy()[mask],
                                      rtol=1e-10, atol=1e-10), f'{stem}_{reduced_col}_source_mismatch')
            if phase == 'all':
                check(rows[0] == count and (np.diff(rows) == 1).all(), 'trace_source_gaps')
                check(np.array_equal(f.phase.to_numpy(), owners.phase.to_numpy()), 'trace_phase_owner')
                counts['rpt'] += int(f.rpt_id.notna().sum())
                counts['ageing'] += int(f.phase.eq('ageing').sum())
                counts['initialization'] += int(f.phase.eq('initialization').sum())
                counts['dva_input_curves'] += int(f.measurement_id.isin(chosen).sum())
            elif phase == 'dva':
                check(f.measurement_id.isin(chosen).all(), 'dva_wrong_measurement')
            elif phase is None:
                check(f.rpt_id.notna().all(), 'nonrpt_in_rpt_file')
            else:
                check(f.phase.eq(phase).all() and owners.phase.eq(phase).all(), f'{stem}_phase')
            check(np.isfinite(f[['current_a', 'voltage_v']].to_numpy()).all(), f'{stem}_nonfinite')
            count += len(f)
        counts[stem] = count
    check(sum(counts[x] for x in ('rpt', 'ageing', 'initialization')) == int(m.row_count.sum()), 'trace_source_count')
    check(counts['dva_input_curves'] == expected_dva, 'dva_trace_count')
    return dict(cell_id=int(s.cell_id.iloc[0]), reconstruction_passed=not errors, errors=sorted(set(errors)),
                source_sha256=meta['source_sha256'], source_rows=int(m.row_count.sum()), trace_rows=counts,
                ecu_segments=int(s.rpt_type.eq('ECU').sum()), scu_segments=int(s.rpt_type.eq('SCU').sum()),
                nominal_capacity_rpts=int(s.capacity_ah.notna().sum()), dcir_rpts=int(s.resistance_ohm.notna().sum()),
                nominal_cc_capacity_rpts=int(s.capacity_cc_ah.notna().sum()), capacity_boundary='CC+CV',
                dva_rpts=len(chosen), missing_measurement_groups=int((~coverage.complete).sum()),
                invalid_capacity_events=int(c.quality_status.ne('valid').sum()),
                invalid_cccv_events=int(totals.quality_status.ne('valid').sum()),
                invalid_pulses=int(pulses.quality_status.ne('valid').sum()),
                full_protocol_acceptance=False,
                note='Reconstruction coverage is distinct from a complete, valid physical check-up or SBI/DVA readiness.')
