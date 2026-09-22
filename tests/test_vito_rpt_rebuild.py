import numpy as np
import pandas as pd
import pytest

from data_ingestion.vito_rpt import summarize_runs, reconstruct


def fixture():
    rows = []
    t = 0.
    def step(number, current, voltages, capacity, duration=60.):
        nonlocal t
        for j, (v, q) in enumerate(zip(voltages, capacity)):
            rows.append(dict(step_index=number, current_a=current, voltage_v=v,
                             timestamp_s=t + j * duration / (len(voltages)-1),
                             recorded_time_s=t + j * duration / (len(voltages)-1),
                             source_row=len(rows), source_timestamp=str(t),
                             discharge_capacity_ah=q, charge_capacity_ah=0.,
                             discharge_energy_wh=0., charge_energy_wh=0.))
        t += duration + .002
    # ECU: nominal, two C/20s. Rest proves full charge despite voltage sag.
    step(18, 0., [4.18, 4.18], [100., 100.])
    step(19, -3.5, [4.06, 3.5, 2.51], [100., 101.5, 103.], 3085.)
    step(93, 0., [4.18, 4.18], [0., 0.])
    step(98, -.175, [4.17, 3.5, 2.5], [0., 1.65, 3.3], 67885.)
    step(103, 0., [4.18, 4.18], [0., 0.])
    step(108, -.175, [4.17, 3.5, 2.5], [0., 1.66, 3.32], 68297.)
    step(329, -1.75, [4., 3.5], [0., 2.])
    # SCU with capacity < old 2.5Ah bound and a known 30s DCIR.
    step(356, 0., [4.18, 4.18], [0., 0.])
    step(357, -3.5, [4.04, 3.5, 2.51], [50., 51., 52.], 2057.)
    step(477, 0., [4.18, 4.18], [0., 0.], 300.)
    step(478, -3.5, [4.1, 4.005], [0., .02916], 30.)
    step(329, -1.75, [4., 3.5], [0., 2.])
    return pd.DataFrame(rows)


def test_all_scu_survive_without_c20_and_late_capacity_is_retained():
    raw = fixture()
    out = reconstruct(summarize_runs(raw), family='cycling', cell_id=78)
    s = out['summary']
    assert s.rpt_type.tolist() == ['ECU', 'SCU']
    assert s.capacity_cc_ah.tolist() == pytest.approx([3., 2.])
    assert s.soh_cc_pct.tolist() == pytest.approx([100., 200/3])
    assert s.capacity_ah.isna().all()  # no CV in this fixture: never backfill CC
    assert s.cycle.isna().all()
    assert s.dva_status.tolist() == ['requires_dva', 'no_c20_measurement']
    assert s[['lli_pct', 'lam_ne_pct', 'lam_pe_pct']].isna().all().all()
    assert out['dva'].step_index.tolist() == [98]
    assert s.capacity_c20_ah.iloc[0] == pytest.approx(3.3)


def test_dcir_uses_nearest_rest_and_pulse_end_with_sign_and_provenance():
    out = reconstruct(summarize_runs(fixture()), family='cycling', cell_id=78)
    d = out['dcir']
    good = d[d.quality_status == 'valid']
    assert len(good) == 1
    assert good.resistance_ohm.iloc[0] == pytest.approx(.05)
    assert good.direction.iloc[0] == 'discharge'
    assert good.pulse_duration_s.iloc[0] == pytest.approx(30.)
    assert good.source_row_start.iloc[0] > good.baseline_source_row.iloc[0]
    assert good.soc_pct.isna().all()
    assert out['summary'].resistance_ohm.iloc[1] == pytest.approx(.05)


def test_repeated_step_numbers_are_not_merged_and_rows_have_one_owner():
    raw = fixture()
    m = summarize_runs(raw)
    assert (m.step_index == 329).sum() == 2
    assert m.row_count.sum() == len(raw)
    assert m.source_row_start.tolist()[0] == 0
    assert (m.source_row_start.iloc[1:].to_numpy() == m.source_row_end.iloc[:-1].to_numpy()+1).all()


def test_protocol_variant_maps_362_to_nominal_not_370():
    raw = fixture()
    # Translate the SCU program by five steps for SOC70-90 driving.
    raw.loc[raw.step_index >= 345, 'step_index'] += 5
    out = reconstruct(summarize_runs(raw), family='driving_70_90', cell_id=86)
    assert out['summary'].capacity_cc_ah.tolist() == pytest.approx([3., 2.])
    assert 362 in out['capacity'].step_index.values


def test_internal_rest_invalidates_capacity_but_does_not_delete_rpt():
    raw = fixture()
    raw.loc[(raw.step_index == 98) & (raw.voltage_v == 3.5), 'current_a'] = 0.
    out = reconstruct(summarize_runs(raw), family='cycling', cell_id=78)
    assert len(out['summary']) == 2
    first = out['capacity'].query('step_index == 98').iloc[0]
    assert first.quality_status != 'valid'
    assert out['dva'].step_index.tolist() == [108]


def test_counter_reset_is_recorded_not_hidden_by_max_minus_min():
    raw = fixture()
    raw.loc[raw.step_index == 19, 'discharge_capacity_ah'] = [100., 0., 3.]
    out = reconstruct(summarize_runs(raw), family='cycling', cell_id=78)
    m = out['capacity'].query('step_index == 19').iloc[0]
    assert 'counter_reset' in m.rejection_reason
    assert m.quality_status == 'invalid'


def test_source_gap_and_nonfinite_inputs_fail_closed():
    raw = fixture()
    raw.loc[3, 'voltage_v'] = np.inf
    with pytest.raises(ValueError, match='finite'):
        summarize_runs(raw)


def test_streaming_run_reduction_is_chunk_size_independent():
    from data_ingestion.vito_rpt import summarize_chunks
    raw = fixture()
    full = summarize_runs(raw)
    split = summarize_chunks([raw.iloc[k:k+4] for k in range(0, len(raw), 4)])
    pd.testing.assert_frame_equal(full, split)


def test_all_ageing_input_produces_empty_rpt_not_crash():
    raw = fixture().query('step_index == 329').copy()
    raw.source_row = np.arange(len(raw))
    out = reconstruct(summarize_runs(raw), family='cycling', cell_id=78)
    assert out['summary'].empty
    assert out['audit']['rpt_count'] == 0


def test_source_timestamp_conversion_keeps_milliseconds(tmp_path):
    from scripts.data_processing.rebuild_vito_rpt import chunks
    path = tmp_path / 'raw.csv'
    pd.DataFrame({'Unnamed: 0': ['2019-01-01 00:00:00.000', '2019-01-01 00:00:00.002'],
                  'Step': [1, 1]}).to_csv(path, index=False)
    f = next(chunks(path))
    assert f.timestamp_s.iloc[1] - f.timestamp_s.iloc[0] == pytest.approx(.002, abs=1e-6)


def test_startup_only_segment_is_not_an_ecu():
    raw = fixture()
    raw.loc[raw.step_index == 329, 'step_index'] = 0
    out = reconstruct(summarize_runs(raw), family='cycling', cell_id=78)
    assert out['summary'].rpt_type.tolist() == ['ECU', 'SCU']
    startup = out['measurements'].query('step_index == 0')
    assert startup.rpt_id.isna().all()
    assert startup.phase.eq('initialization').all()


def test_restart_soc_conditioning_is_not_an_ecu():
    raw = fixture()
    raw.loc[raw.step_index == 329, 'step_index'] = 319
    # Separate the second preparation from the prior ECU using a real restart.
    rows = raw.index[raw.step_index == 319].tolist()
    raw.loc[rows[0], 'step_index'] = 0
    out = reconstruct(summarize_runs(raw), family='cycling', cell_id=86)
    assert len(out['summary']) == 2


def test_scu_restart_without_intervening_ageing_is_a_new_rpt():
    raw = fixture()
    scu = raw[raw.step_index >= 345].copy()
    # Real Cell91 restarts at 358 after a truncated 378, with no ageing rows.
    scu.loc[scu.step_index == 356, 'step_index'] = 345
    second = scu.copy()
    second.timestamp_s += 86400
    raw = pd.concat([scu, second], ignore_index=True)
    raw.source_row = np.arange(len(raw))
    out = reconstruct(summarize_runs(raw), family='cycling', cell_id=78)
    assert len(out['summary']) == 2


def test_dst_is_preserved_but_never_dcir_or_sbi():
    raw = fixture()
    raw.loc[raw.step_index == 478, 'step_index'] = 70
    out = reconstruct(summarize_runs(raw), family='cycling', cell_id=78)
    assert out['measurements'].query('step_index == 70').measurement_role.eq('dst').all()
    assert out['dcir'].empty or not out['dcir'].step_index.eq(70).any()
    assert not out['sbi'].step_index.eq(70).any()


def test_coverage_reports_missing_measurements_instead_of_certifying_partial():
    out = reconstruct(summarize_runs(fixture()), family='cycling', cell_id=78)
    report = out['coverage']
    assert report.query('rpt_id == 0 and item == "nominal_capacity"').missing_steps.iloc[0] == '29'
    assert not report.complete.all()


def test_resistance_rejects_nonadjacent_in_time_baseline():
    raw = fixture()
    raw.loc[raw.step_index == 478, 'timestamp_s'] += 90
    out = reconstruct(summarize_runs(raw), family='cycling', cell_id=78)
    assert out['dcir'].resistance_ohm.isna().all()


def test_dcir_rejects_pulse_ending_in_current_limitation():
    raw = fixture()
    raw.loc[raw.index[raw.step_index == 478][-1], 'current_a'] = -2.
    out = reconstruct(summarize_runs(raw), family='cycling', cell_id=78)
    assert out['dcir'].resistance_ohm.isna().all()
    assert 'end_current' in out['dcir'].rejection_reason.iloc[0]


def test_capacity_soh_is_separate_for_each_protocol():
    out = reconstruct(summarize_runs(fixture()), family='cycling', cell_id=78)
    c = out['capacity']
    assert c.query('step_index == 357').soh_protocol_pct.iloc[0] == pytest.approx(200/3)
    assert c.query('step_index == 98').soh_protocol_pct.iloc[0] == pytest.approx(100)


def test_two_c_is_preserved_as_measurement_but_outside_current_sbi_gate():
    raw = fixture()
    raw.loc[raw.step_index == 98, 'current_a'] = -7.
    raw.loc[raw.step_index == 98, 'step_index'] = 148
    out = reconstruct(summarize_runs(raw), family='cycling', cell_id=78)
    row = out['sbi'].query('step_index == 148').iloc[0]
    assert row.quality_status == 'valid'
    assert row.sbi_status == 'ineligible_rate'


@pytest.mark.parametrize('with_cv', [False, True])
def test_trace_export_covers_every_raw_row_once(tmp_path, with_cv):
    import hashlib
    import json
    from scripts.data_processing.rebuild_vito_rpt import RENAME, _rebuild_detailed as rebuild
    raw = cccv_fixture() if with_cv else fixture()
    raw['source_timestamp'] = pd.to_datetime(raw.timestamp_s, unit='s').astype(str)
    source = raw.drop(columns=['source_row', 'timestamp_s']).rename(columns={v:k for k,v in RENAME.items()})
    root = tmp_path / 'data'
    path = root / 'raw/example.csv'
    path.parent.mkdir(parents=True)
    source.to_csv(path, index=False)
    payload = path.read_bytes()
    entry = dict(name=path.name, cell_id=78, protocol_family='cycling', temperature_k=298.15,
                 size_bytes=len(payload), md5=hashlib.md5(payload).hexdigest())
    target = tmp_path / 'cell_78'
    rebuild(entry, root, target, dict(actual_sha256=hashlib.sha256(payload).hexdigest()), False)
    joined = pd.concat([pd.read_csv(target / (x+'_traces.csv')) for x in ['rpt','ageing','initialization']])
    assert sorted(joined.source_row) == list(range(len(raw)))
    assert joined.source_row.is_unique
    audit = json.loads((target / 'coverage_audit.json').read_text())
    assert audit['trace_export_status'] == 'complete'
    from data_ingestion.vito_rpt_audit import audit_cell
    assert audit_cell(target)['reconstruction_passed']
    summary = pd.read_csv(target / 'summary.csv')
    summary.loc[0, 'cycle'] = 250
    summary.to_csv(target / 'summary.csv', index=False)
    assert not audit_cell(target)['reconstruction_passed']
    summary['cycle'] = np.nan
    summary.to_csv(target / 'summary.csv', index=False)
    second = tmp_path / 'reused_cell_78'
    rebuild(entry, root, second, dict(actual_sha256=hashlib.sha256(payload).hexdigest()), False,
            inventory=target, reuse_traces=True)
    pd.testing.assert_frame_equal(pd.read_csv(second / 'summary.csv'), pd.read_csv(target / 'summary.csv'))
    assert audit_cell(second)['reconstruction_passed']
    if with_cv:
        mixed = pd.read_csv(second / 'summary.csv')
        original = mixed.copy()
        mixed.loc[0, 'capacity_ah'] = mixed.capacity_cc_ah.iloc[0]
        mixed.to_csv(second / 'summary.csv', index=False)
        assert not audit_cell(second)['reconstruction_passed']
        original.to_csv(second / 'summary.csv', index=False)
        totals = pd.read_csv(second / 'cccv_capacity_measurements.csv')
        original_totals = totals.copy()
        totals.loc[0, 'timestamp_end_s'] -= 1
        totals.to_csv(second / 'cccv_capacity_measurements.csv', index=False)
        assert not audit_cell(second)['reconstruction_passed']
        totals = original_totals
        totals.loc[0, 'cv_measurement_id'] = totals.cc_measurement_id.iloc[0]
        totals.to_csv(second / 'cccv_capacity_measurements.csv', index=False)
        assert not audit_cell(second)['reconstruction_passed']
    measurements = pd.read_csv(second / 'measurements.csv')
    measurements.loc[measurements.step_index == 19, 'capacity_end_ah'] += 1
    measurements.to_csv(second / 'measurements.csv', index=False)
    assert not audit_cell(second)['reconstruction_passed']
    with pytest.raises(FileExistsError):
        rebuild(entry, root, target, dict(actual_sha256=''), False)


def cccv_fixture():
    parts = []
    for _, block in fixture().groupby(fixture().step_index.ne(fixture().step_index.shift()).cumsum(), sort=False):
        parts.append(block.copy())
        if block.step_index.iloc[0] in (19, 357):
            step = int(block.step_index.iloc[0])
            q = block.discharge_capacity_ah.iloc[-1]
            tail_increment = .2 if step == 19 else .1
            cv = block.iloc[:2].copy()
            cv['step_index'] = step + 1
            cv['current_a'] = [-.5, -.05]
            cv['voltage_v'] = 2.5
            cv['discharge_capacity_ah'] = [q+.01, q+tail_increment]
            cv['timestamp_s'] = [0., 600.]
            rest = cv.copy()
            rest['step_index'] = step + 2
            rest['current_a'] = 0.
            rest['voltage_v'] = [2.51, 2.8]
            rest['discharge_capacity_ah'] = q+tail_increment
            parts.extend([cv, rest])
    t = 0.
    for part in parts:
        part['timestamp_s'] = part.timestamp_s - part.timestamp_s.iloc[0] + t
        part['recorded_time_s'] = part.timestamp_s
        t = part.timestamp_s.iloc[-1] + .002
    f = pd.concat(parts, ignore_index=True)
    f['source_row'] = np.arange(len(f))
    return f


def test_cccv_main_capacity_includes_transition_increment_and_independent_soh():
    out = reconstruct(summarize_runs(cccv_fixture()), family='cycling', cell_id=78)
    s = out['summary']
    assert s.capacity_ah.tolist() == pytest.approx([3.2, 2.1])
    assert s.soh_pct.tolist() == pytest.approx([100., 2.1/3.2*100])
    assert s.capacity_cc_ah.tolist() == pytest.approx([3., 2.])
    assert s.soh_cc_pct.tolist() == pytest.approx([100., 2/3*100])
    event = out['cccv'].iloc[0]
    cv = out['measurements'].query('step_index == 20').iloc[0]
    assert event.timestamp_end_s == cv.timestamp_end_s
    assert event.voltage_end_v == cv.voltage_end_v
    assert event.row_count == event.source_row_end-event.source_row_start+1
    assert event.cc_soh_protocol_pct == pytest.approx(100.)
    assert 'soh_protocol_pct' not in out['cccv'].columns  # never label CC SOH as CC+CV
    assert event.transition_increment_ah == pytest.approx(.01)
    assert event.capacity_cv_increment_ah == pytest.approx(.2)
    assert event.source_row_end > out['sbi'].query('step_index == 19').source_row_end.iloc[0]
    assert out['sbi'].query('step_index == 19').capacity_cc_ah.iloc[0] == pytest.approx(3.)
    assert out['dva'].step_index.tolist() == [98]


@pytest.mark.parametrize('problem', ['missing_cv', 'cv_reset', 'bridge_reset', 'no_rest', 'wrong_voltage', 'reverse_current'])
def test_bad_cv_never_backfills_main_capacity_or_invalidates_independent_cc(problem):
    f = cccv_fixture()
    if problem == 'missing_cv': f.loc[f.step_index == 20, 'step_index'] = 22
    elif problem == 'cv_reset': f.loc[f.step_index == 20, 'discharge_capacity_ah'] = [103.01, .2]
    elif problem == 'bridge_reset': f.loc[f.step_index == 20, 'discharge_capacity_ah'] = [.01, .2]
    elif problem == 'no_rest': f.loc[f.step_index == 21, 'current_a'] = 1.
    elif problem == 'wrong_voltage': f.loc[f.step_index == 20, 'voltage_v'] = 3.5
    else: f.loc[f.step_index == 20, 'current_a'] = .5
    out = reconstruct(summarize_runs(f), family='cycling', cell_id=78)
    assert np.isnan(out['summary'].capacity_ah.iloc[0])
    assert out['summary'].capacity_cc_ah.iloc[0] == pytest.approx(3.)
    assert out['summary'].soh_pct.iloc[1] == pytest.approx(100.)
    assert out['cccv'].iloc[0].quality_status == 'invalid'
    assert out['cccv'].iloc[0].rejection_reason
    assert out['sbi'].query('step_index == 19').quality_status.iloc[0] == 'valid'
