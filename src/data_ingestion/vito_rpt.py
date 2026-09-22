"""Source-row preserving VITO check-up reconstruction (not SBI inference).

Step maps are empirical PEC program variants, not physical cycle counters.
All measurements survive, including rejected and incomplete check-ups.
"""
import numpy as np
import pandas as pd


def summarize_chunks(chunks):
    """Carry the final run so chunk edges never create false measurements."""
    tail, parts = None, []
    for chunk in chunks:
        f = pd.concat([tail, chunk], ignore_index=True) if tail is not None else chunk
        starts = np.flatnonzero(f.step_index.ne(f.step_index.shift()).to_numpy())
        last = starts[-1]
        if last:
            parts.append(summarize_runs(f.iloc[:last]))
        tail = f.iloc[last:].copy()
    if tail is not None:
        parts.append(summarize_runs(tail))
    return pd.concat(parts, ignore_index=True)


def summarize_runs(frame):
    """Reduce contiguous Step runs; caller must carry a chunk's last run."""
    numeric = ['current_a', 'voltage_v', 'timestamp_s', 'recorded_time_s',
               'discharge_capacity_ah', 'source_row', 'step_index']
    if not np.isfinite(frame[numeric].to_numpy()).all():
        raise ValueError('source measurements must be finite')
    if not frame.source_row.diff().iloc[1:].eq(1).all():
        raise ValueError('source rows must be contiguous')
    f = frame.copy()
    run = f.step_index.ne(f.step_index.shift()).cumsum()
    group = f.groupby(run, sort=False)
    median = group.current_a.transform('median')
    f['unstable'] = (f.current_a - median).abs() > np.maximum(.01, median.abs() * .05)
    f['counter_reset'] = group.discharge_capacity_ah.diff().lt(-1e-5)
    f['time_reversal'] = group.timestamp_s.diff().lt(0)
    # An interruption within a discharge cannot be treated as one CC curve.
    interior = group.cumcount().gt(0) & group.cumcount(ascending=False).gt(0)
    f['internal_non_discharge'] = interior & median.lt(0) & f.current_a.ge(-.01)
    spec = dict(step_index=('step_index', 'first'), row_count=('source_row', 'size'),
                source_row_start=('source_row', 'first'), source_row_end=('source_row', 'last'),
                timestamp_start_s=('timestamp_s', 'first'), timestamp_end_s=('timestamp_s', 'last'),
                recorded_start_s=('recorded_time_s', 'first'), recorded_end_s=('recorded_time_s', 'last'),
                source_timestamp_start=('source_timestamp', 'first'), source_timestamp_end=('source_timestamp', 'last'),
                voltage_start_v=('voltage_v', 'first'), voltage_end_v=('voltage_v', 'last'),
                voltage_min_v=('voltage_v', 'min'), voltage_max_v=('voltage_v', 'max'),
                current_median_a=('current_a', 'median'), current_std_a=('current_a', 'std'),
                current_end_a=('current_a', 'last'), current_min_a=('current_a', 'min'),
                current_max_a=('current_a', 'max'), unstable_fraction=('unstable', 'mean'),
                counter_reset=('counter_reset', 'any'), time_reversal=('time_reversal', 'any'),
                internal_non_discharge=('internal_non_discharge', 'any'),
                capacity_start_ah=('discharge_capacity_ah', 'first'), capacity_end_ah=('discharge_capacity_ah', 'last'))
    out = f.groupby(run, sort=False).agg(**spec).reset_index(drop=True)
    out['duration_s'] = out.timestamp_end_s - out.timestamp_start_s
    return out


def build_cccv_capacities(measurements, cc_capacities):
    """Join only adjacent same-RPT CC/CV runs; never synthesize a missing tail.

    The cumulative counter spans the CC→CV sample gap. Summing the two run
    increments alone would lose that transition's measured capacity.
    """
    records = []
    for _, cc in cc_capacities.iterrows():
        if cc.measurement_role == 'c20_capacity':
            continue
        idx = int(cc.measurement_id)
        record = cc.to_dict() | dict(cc_measurement_id=idx, cv_measurement_id=np.nan,
            cc_quality_status=cc.quality_status,
            completion_rest_measurement_id=np.nan, capacity_cc_ah=cc.capacity_ah,
            capacity_boundary='CC+CV', capacity_cccv_raw_ah=np.nan, capacity_ah=np.nan,
            transition_increment_ah=np.nan, capacity_cv_increment_ah=np.nan,
            cv_recorded_increment_ah=np.nan, cc_cv_gap_s=np.nan, cv_to_rest_gap_s=np.nan,
            extraction_method='cv_end_counter_minus_cc_start_counter')
        # These reductions describe CC only, not the variable-current envelope.
        for key in ('current_median_a', 'current_std_a', 'unstable_fraction',
                    'counter_reset', 'time_reversal', 'internal_non_discharge',
                    'soh_protocol_pct', 'reference_capacity_ah', 'reference_measurement_id'):
            record['cc_'+key] = record.pop(key)
        reasons = [] if cc.quality_status == 'valid' else ['invalid_cc:'+cc.rejection_reason]
        cv = measurements.iloc[idx+1] if idx+1 < len(measurements) else None
        adjacent = (cv is not None and pd.notna(cv.rpt_id) and cv.rpt_id == cc.rpt_id
                    and cv.step_index == cc.step_index+1 and cv.measurement_role == 'cv'
                    and cv.source_row_start == cc.source_row_end+1)
        if not adjacent:
            reasons.append('missing_adjacent_same_rpt_cv')
        else:
            total = cv.capacity_end_ah - cc.capacity_start_ah
            bridge = cv.capacity_start_ah - cc.capacity_end_ah
            record.update(cv_measurement_id=int(cv.measurement_id), source_row_end=int(cv.source_row_end),
                row_count=int(cv.source_row_end-cc.source_row_start+1),
                timestamp_end_s=cv.timestamp_end_s, recorded_end_s=cv.recorded_end_s,
                source_timestamp_end=cv.source_timestamp_end, duration_s=cv.timestamp_end_s-cc.timestamp_start_s,
                voltage_end_v=cv.voltage_end_v, current_end_a=cv.current_end_a,
                voltage_min_v=min(cc.voltage_min_v, cv.voltage_min_v),
                voltage_max_v=max(cc.voltage_max_v, cv.voltage_max_v),
                current_min_a=min(cc.current_min_a, cv.current_min_a),
                current_max_a=max(cc.current_max_a, cv.current_max_a),
                capacity_end_ah=cv.capacity_end_ah, capacity_cccv_raw_ah=total,
                transition_increment_ah=bridge, capacity_cv_increment_ah=cv.capacity_end_ah-cc.capacity_end_ah,
                cv_recorded_increment_ah=cv.capacity_end_ah-cv.capacity_start_ah,
                cc_cv_gap_s=cv.timestamp_start_s-cc.timestamp_end_s)
            if cv.counter_reset or bridge < -1e-5 or cv.capacity_end_ah < cv.capacity_start_ah:
                reasons.append('cv_counter_reset')
            if cv.current_median_a >= 0 or cv.current_max_a > .01:
                reasons.append('cv_not_discharge')
            if cv.voltage_min_v < 2.4 or cv.voltage_max_v > 2.6:
                reasons.append('cv_not_at_2p5v')
            if cv.time_reversal or cv.duration_s <= 0 or record['cc_cv_gap_s'] < 0:
                reasons.append('invalid_cv_time')
            if not 0 < total <= 3.8:
                reasons.append('invalid_cccv_increment')
            rest = measurements.iloc[idx+2] if idx+2 < len(measurements) else None
            completed = (rest is not None and pd.notna(rest.rpt_id) and rest.rpt_id == cc.rpt_id
                         and rest.source_row_start == cv.source_row_end+1
                         and rest.step_index > cv.step_index and abs(rest.current_median_a) <= .01
                         and rest.timestamp_start_s >= cv.timestamp_end_s)
            if not completed:
                reasons.append('cv_completion_unverified')
            else:
                record.update(completion_rest_measurement_id=int(rest.measurement_id),
                              cv_to_rest_gap_s=rest.timestamp_start_s-cv.timestamp_end_s)
            if not reasons:
                record['capacity_ah'] = total
        record.update(quality_status='invalid' if reasons else 'valid', rejection_reason=';'.join(reasons))
        records.append(record)
    return pd.DataFrame(records)


def apply_cccv_summary(summary, events):
    """Preserve the independent CC anchor; primary SOH has its own CC+CV anchor."""
    s = summary.copy()
    s['capacity_cc_ah'] = s.capacity_ah
    s['soh_cc_pct'] = s.soh_pct
    s['capacity_cc_measurement_id'] = s.capacity_measurement_id
    s['nominal_cc_count'] = s.nominal_count
    s['capacity_ah'] = np.nan
    s['capacity_measurement_id'] = np.nan
    s['capacity_cv_measurement_id'] = np.nan
    s['nominal_count'] = 0
    s['capacity_status'] = 'no_valid_nominal_cccv'
    if len(events):
        nominal = events[(events.measurement_role == 'nominal_capacity') & (events.quality_status == 'valid')]
        for rpt, group in nominal.groupby('rpt_id', sort=False):
            first = group.iloc[0]
            mask = s.rpt_id == rpt
            s.loc[mask, 'capacity_ah'] = first.capacity_ah
            s.loc[mask, 'capacity_measurement_id'] = first.cc_measurement_id
            s.loc[mask, 'capacity_cv_measurement_id'] = first.cv_measurement_id
            s.loc[mask, 'nominal_count'] = len(group)
            s.loc[mask, 'capacity_status'] = 'valid_cccv'
    first = s[s.capacity_ah.notna()]
    baseline = first.capacity_ah.iloc[0] if len(first) else np.nan
    s['reference_capacity_ah'] = baseline
    s['reference_capacity_rpt_id'] = first.rpt_id.iloc[0] if len(first) else np.nan
    s['soh_pct'] = s.capacity_ah / baseline * 100
    s['capacity_boundary'] = 'CC+CV'
    s.loc[s.nominal_count < 2, 'coverage_status'] = 'partial_or_invalid_measurements'
    return s


def reconstruct(runs, *, family, cell_id):
    shift = {'cycling': 0, 'driving_70_90': 5, 'driving_10_90': 13,
             'driving_power': 13}[family]
    m = runs.reset_index(drop=True).copy()
    m['measurement_id'] = np.arange(len(m))
    m['phase'] = np.select([m.step_index < 329, m.step_index >= 345 + shift],
                           ['ECU', 'SCU'], default='ageing')
    # DST has internal backward jumps; only actual program restarts split it.
    boundary = m.phase.ne(m.phase.shift()) | (m.step_index.eq(0) & m.step_index.shift().ne(0))
    boundary |= m.step_index.eq(345 + shift) & m.step_index.shift().gt(345 + shift)
    m['session_id'] = boundary.cumsum() - 1
    m['rpt_id'] = pd.Series(pd.NA, index=m.index, dtype='Int64')
    m['measurement_role'] = np.where(m.current_median_a.abs() <= .01, 'rest',
                                    np.where(m.current_median_a < 0, 'discharge_other', 'charge_other'))
    m.loc[m.step_index.between(69, 88), 'measurement_role'] = 'dst'
    cv_steps = {10, 17, 20, 27, 30, 63, 92, 116, 119, 126, 129, 136, 139,
                146, 149, 226, 307, 320, 348+shift, 355+shift, 358+shift,
                365+shift, 368+shift, 471+shift, 552+shift, 565+shift}
    m.loc[m.step_index.isin(cv_steps), 'measurement_role'] = 'cv'
    rates = {19: 1., 29: 1., 98: .05, 108: .05, 118: 1/3, 128: .5, 138: 1., 148: 2.,
             357 + shift: 1., 367 + shift: 1.}
    capacities, pulses, summaries, coverage = [], [], [], []
    for _, block in m.groupby('session_id', sort=False):
        if block.phase.iloc[0] == 'ageing':
            continue
        if block.phase.iloc[0] == 'ECU' and set(block.step_index) <= {0, 1, 2, 319, 320, 321, 322}:
            m.loc[block.index, 'phase'] = 'initialization'
            continue
        rpt = len(summaries)
        m.loc[block.index, 'rpt_id'] = rpt
        kind = block.phase.iloc[0]
        pulse_offset = 0 if kind == 'ECU' else 245 + shift
        charge_steps = set(range(156+pulse_offset, 223+pulse_offset, 6))
        discharge_steps = set(range(233+pulse_offset, 300+pulse_offset, 6))
        caps, ds = [], []
        for idx, row in block.iterrows():
            step = int(row.step_index)
            prev = m.iloc[idx-1] if idx else None
            contiguous = prev is not None and prev.source_row_end + 1 == row.source_row_start
            preceding_rest = contiguous and abs(prev.current_median_a) <= .01
            rec = row.to_dict() | {'rpt_id': rpt, 'rpt_type': kind}
            if step in rates:
                reasons = []
                if row.counter_reset: reasons.append('counter_reset')
                if row.time_reversal or row.duration_s <= 0: reasons.append('invalid_time')
                if row.internal_non_discharge or row.unstable_fraction > .1: reasons.append('not_constant_current')
                if abs(row.current_median_a + 3.5 * rates[step]) > 3.5 * rates[step] * .05:
                    reasons.append('unexpected_current')
                if row.voltage_end_v > 2.6: reasons.append('incomplete_discharge')
                # Loaded first voltage is not OCV; rest before load establishes full charge.
                if not (preceding_rest and prev.voltage_end_v >= 4.1): reasons.append('full_charge_unverified')
                capacity = row.capacity_end_ah - row.capacity_start_ah
                if capacity <= 0 or capacity > 3.8: reasons.append('invalid_capacity_increment')
                role = 'c20_capacity' if step in (98, 108) else ('nominal_capacity' if step in (19, 29, 357+shift, 367+shift) else 'rate_capacity')
                rec.update(capacity_ah=capacity, c_rate=rates[step], measurement_role=role,
                           quality_status='invalid' if reasons else 'valid', rejection_reason=';'.join(reasons),
                           extraction_method='last_minus_first_discharge_counter',
                           baseline_source_row=prev.source_row_end if preceding_rest else np.nan)
                m.loc[idx, 'measurement_role'] = role
                caps.append(rec)
            # All short non-rest runs remain in inventory; only 30s 1C pulses yield DCIR.
            if step in charge_steps | discharge_steps:
                reasons = []
                if not 29 <= row.duration_s <= 31: reasons.append('not_30s')
                if abs(abs(row.current_median_a)-3.5) > .175 or row.unstable_fraction > .1:
                    reasons.append('not_constant_1c')
                expected_current = 3.5 if step in charge_steps else -3.5
                if abs(row.current_end_a - expected_current) > .175:
                    reasons.append('end_current_not_expected_1c')
                if not preceding_rest: reasons.append('no_adjacent_rest')
                if preceding_rest and not 0 <= row.timestamp_start_s - prev.timestamp_end_s <= 1:
                    reasons.append('baseline_time_gap')
                dv = row.voltage_end_v - prev.voltage_end_v if preceding_rest else np.nan
                di = row.current_end_a - prev.current_end_a if preceding_rest else np.nan
                resistance = dv / di if np.isfinite(di) and abs(di) > .01 else np.nan
                if not np.isfinite(resistance) or resistance <= 0: reasons.append('invalid_resistance')
                rec = row.to_dict() | dict(rpt_id=rpt, rpt_type=kind,
                    direction='discharge' if row.current_median_a < 0 else 'charge',
                    pulse_duration_s=row.duration_s, delta_voltage_v=dv, delta_current_a=di,
                    baseline_voltage_v=prev.voltage_end_v if preceding_rest else np.nan,
                    baseline_current_a=prev.current_end_a if preceding_rest else np.nan,
                    resistance_ohm=resistance if not reasons else np.nan, soc_pct=np.nan,
                    baseline_source_row=prev.source_row_end if preceding_rest else np.nan,
                    quality_status='invalid' if reasons else 'valid', rejection_reason=';'.join(reasons),
                    extraction_method='pulse_end_minus_adjacent_rest_end')
                ds.append(rec)
                m.loc[idx, 'measurement_role'] = 'pulse_candidate'
        capacities.extend(caps)
        pulses.extend(ds)
        expected = dict(nominal_capacity={19, 29} if kind == 'ECU' else {357+shift, 367+shift},
                        charge_pulses=charge_steps, discharge_pulses=discharge_steps)
        if kind == 'ECU':
            expected.update(c20_capacity={98, 108}, rate_capacity={118, 128, 138, 148}, dst=set(range(69, 89)))
        for item, steps in expected.items():
            present = set(block.step_index) & steps
            relevant = ds if 'pulses' in item else caps
            invalid = {int(x['step_index']) for x in relevant if x['quality_status'] != 'valid'} & steps
            coverage.append(dict(rpt_id=rpt, rpt_type=kind, item=item, expected_count=len(steps),
                present_count=len(present), missing_steps=','.join(map(str, sorted(steps-present))),
                invalid_steps=','.join(map(str, sorted(invalid))), complete=present == steps,
                extraction_valid=(present == steps and not invalid) if item != 'dst' else False,
                note='presence_only_dynamic_not_SBI' if item == 'dst' else 'invalid_runs_retained_with_reasons'))
        valid = [x for x in caps if x['quality_status'] == 'valid']
        nominal = [x for x in valid if x['measurement_role'] == 'nominal_capacity']
        low = [x for x in valid if x['measurement_role'] == 'c20_capacity']
        discharge = [x for x in ds if x['quality_status'] == 'valid' and x['direction'] == 'discharge']
        summaries.append(dict(cell_id=cell_id, rpt_id=rpt, rpt_type=kind, cycle=np.nan,
            source_row_start=block.source_row_start.iloc[0], source_row_end=block.source_row_end.iloc[-1],
            timestamp_start_s=block.timestamp_start_s.iloc[0], timestamp_end_s=block.timestamp_end_s.iloc[-1],
            source_timestamp_start=block.source_timestamp_start.iloc[0], source_timestamp_end=block.source_timestamp_end.iloc[-1],
            capacity_ah=nominal[0]['capacity_ah'] if nominal else np.nan,
            capacity_measurement_id=nominal[0]['measurement_id'] if nominal else np.nan,
            capacity_c20_ah=low[0]['capacity_ah'] if low else np.nan,
            dva_measurement_id=low[0]['measurement_id'] if low else np.nan,
            resistance_ohm=discharge[0]['resistance_ohm'] if discharge else np.nan,
            resistance_measurement_id=discharge[0]['measurement_id'] if discharge else np.nan,
            resistance_status='available_first_discharge_pulse_soc_unverified' if discharge else 'no_valid_pulse',
            dva_status='requires_dva' if low else 'no_c20_measurement',
            lli_pct=np.nan, lam_ne_pct=np.nan, lam_pe_pct=np.nan,
            physical_cycle_status='not_available_from_source', baseline_status='first_observed_not_proven_bol',
            nominal_count=len(nominal), c20_count=len(low), valid_discharge_pulses=len(discharge),
            valid_charge_pulses=sum(x['quality_status']=='valid' and x['direction']=='charge' for x in ds)))
    s = pd.DataFrame(summaries)
    if s.empty:
        empty = pd.DataFrame()
        return dict(measurements=m, summary=s, capacity=empty, dcir=empty,
                    dva=empty, sbi=empty, cccv=empty, coverage=empty, audit=dict(rpt_count=0, full_protocol_acceptance=False))
    for col, dest in [('capacity_ah', 'soh_pct'), ('capacity_c20_ah', 'soh_c20_pct')]:
        first = s[col].dropna()
        s[dest] = s[col] / first.iloc[0] * 100 if len(first) else np.nan
    s['interval_days'] = s.timestamp_start_s.diff() / 86400
    s['rpt_duration_s'] = s.timestamp_end_s - s.timestamp_start_s
    s['coverage_status'] = np.where((s.nominal_count >= 2) & (s.valid_discharge_pulses > 0)
        & (s.valid_charge_pulses > 0) & ((s.rpt_type == 'SCU') | (s.c20_count >= 2)),
        'core_measurements_present_protocol_review_required', 'partial_or_invalid_measurements')
    c = pd.DataFrame(capacities)
    d = pd.DataFrame(pulses)
    if len(c):
        c['capacity_cc_ah'] = c.capacity_ah
        c['capacity_boundary'] = 'CC'
        c['soh_protocol_pct'] = np.nan
        c['reference_capacity_ah'] = np.nan
        c['reference_measurement_id'] = np.nan
        for _, group in c.groupby(['measurement_role', 'c_rate'], sort=False):
            good = group[group.quality_status.eq('valid')]
            if len(good):
                reference = good.iloc[0]
                c.loc[good.index, 'reference_capacity_ah'] = reference.capacity_ah
                c.loc[good.index, 'reference_measurement_id'] = reference.measurement_id
                c.loc[good.index, 'soh_protocol_pct'] = good.capacity_ah / reference.capacity_ah * 100
    dva = c[c.measurement_id.isin(s.dva_measurement_id.dropna())].copy() if len(c) else c.copy()
    candidates = c.copy()
    if len(c):
        candidates['sbi_status'] = np.where(c.quality_status.eq('valid'), 'training_protocol_unverified', 'ineligible_curve')
        candidates.loc[~c.c_rate.isin([.05, 1/3, .5, 1.]), 'sbi_status'] = 'ineligible_rate'
        candidates['posterior_authorized'] = False
    cccv = build_cccv_capacities(m, c)
    s = apply_cccv_summary(s, cccv)
    for rpt, block in m[m.rpt_id.notna()].groupby('rpt_id', sort=False):
        kind = s.loc[s.rpt_id == rpt, 'rpt_type'].iloc[0]
        steps = {20, 30} if kind == 'ECU' else {358+shift, 368+shift}
        present = set(block.step_index) & steps
        events = cccv[(cccv.rpt_id == rpt) & (cccv.measurement_role == 'nominal_capacity')] if len(cccv) else cccv
        invalid = {int(x)+1 for x in events.loc[events.quality_status != 'valid', 'step_index']} if len(events) else set()
        coverage.append(dict(rpt_id=rpt, rpt_type=kind, item='nominal_cv_completion', expected_count=2,
            present_count=len(present), missing_steps=','.join(map(str, sorted(steps-present))),
            invalid_steps=','.join(map(str, sorted(invalid))), complete=present == steps,
            extraction_valid=present == steps and not invalid and len(events) == 2,
            note='CC+CV requires continuous counter and following rest; CC/SBI eligibility is separate'))
    audit = dict(raw_row_count=int(m.row_count.sum()), measurement_count=len(m), rpt_count=len(s),
        ecu_count=int(s.rpt_type.eq('ECU').sum()), scu_count=int(s.rpt_type.eq('SCU').sum()),
        gapfree_source_rows=bool(m.source_row_start.iloc[0] == 0 and
            (m.source_row_start.iloc[1:].to_numpy() == m.source_row_end.iloc[:-1].to_numpy()+1).all()),
        time_reversal_runs=int(m.time_reversal.sum()),
        negative_rpt_intervals=int(s.interval_days.lt(0).sum()),
        full_protocol_acceptance=False,
        acceptance_reason='Core presence is not complete protocol/SOC/DST acceptance; review per-RPT inventory.')
    return dict(measurements=m, summary=s, capacity=c, cccv=cccv, dcir=d, dva=dva, sbi=candidates,
                coverage=pd.DataFrame(coverage), audit=audit)
