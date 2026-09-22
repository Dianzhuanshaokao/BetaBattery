import pandas as pd
import pytest

from data_ingestion.vito_scu_validation import ecu_validation_inventory, select_input_traces


def measurements():
    steps = [18,19,20,29,30,69,98,108,118,155,156,157,232,233,234,299,300,345]
    return pd.DataFrame([dict(measurement_id=i, rpt_id=0 if s<329 else 1,
        phase='ECU' if s<329 else 'SCU',step_index=s,
        source_row_start=i*10,source_row_end=i*10+9,
        timestamp_start_s=i*100.,timestamp_end_s=i*100.+90.,row_count=10)
        for i,s in enumerate(steps)])


def test_c20_dst_and_rate_tests_never_enter_scu_equivalent_input():
    m=measurements();before=m.copy(deep=True)
    records=ecu_validation_inventory(m)
    assert len(records)==1
    r=records[0]
    selected=m[m.measurement_id.isin(r['input_measurement_ids'])]
    assert set(selected.step_index)=={18,19,20,29,30,155,156,157,232,233,234,299,300}
    assert r['comparison_c20_measurement_ids']==[6,7]
    assert not set(r['input_measurement_ids']) & set(r['comparison_c20_measurement_ids'])
    assert r['publication_authorized'] is False
    pd.testing.assert_frame_equal(m,before)


def test_partial_ecu_is_retained_without_claiming_eligibility():
    m=measurements().query('step_index in [18,19,20]')
    r=ecu_validation_inventory(m)[0]
    assert r['comparison_c20_measurement_ids']==[]
    assert r['discharge_pulse_count']==0
    assert r['nominal_cc_count']==1


def test_trace_selection_excludes_hidden_measurements_and_checks_row_ownership():
    m=measurements();record=ecu_validation_inventory(m)[0]
    traces=pd.DataFrame([dict(measurement_id=r.measurement_id,source_row=s,rpt_id=r.rpt_id)
        for r in m.itertuples() for s in range(r.source_row_start,r.source_row_end+1)])
    selected=select_input_traces(traces,m,record)
    assert not selected.measurement_id.isin(record['comparison_c20_measurement_ids']).any()
    bad=traces.copy();bad.loc[0,'source_row']=999
    with pytest.raises(ValueError,match='source rows'):
        select_input_traces(bad,m,record)


def test_trace_selection_rejects_a_foreign_rpt():
    m=measurements();record=ecu_validation_inventory(m)[0]
    traces=pd.DataFrame([dict(measurement_id=r.measurement_id,source_row=s,rpt_id=99)
        for r in m.itertuples() for s in range(r.source_row_start,r.source_row_end+1)])
    with pytest.raises(ValueError,match='RPT'):
        select_input_traces(traces,m,record)


def test_pilot_comparison_is_read_only_after_input_fits(tmp_path,monkeypatch):
    import json
    from pathlib import Path
    import scripts.data_processing.pilot_vito_scu_rc as pilot
    cell=tmp_path/'cell_78';cell.mkdir()
    output=tmp_path/'output';output.mkdir()
    comparison=tmp_path/'comparison';comparison.mkdir()
    baseline=tmp_path/'baseline';baseline.mkdir()
    m=measurements();m.to_csv(cell/'measurements.csv',index=False)
    sha='a'*64
    (cell/'metadata.json').write_text(json.dumps(dict(cell_id=78,preprocessing=dict(source_sha256=sha))))
    pd.DataFrame([dict(measurement_id=13,rpt_id=0,direction='discharge')]).to_csv(cell/'dcir_measurements.csv',index=False)
    pd.DataFrame([dict(measurement_id=i,rpt_id=0,step_index=s) for i,s in [(1,19),(3,29)]]).to_csv(cell/'capacity_measurements.csv',index=False)
    pd.DataFrame([dict(rpt_id=0,capacity_ah=3.5)]).to_csv(cell/'cccv_capacity_measurements.csv',index=False)
    traces=[]
    for r in m.itertuples():
        for k in range(10):
            traces.append(dict(measurement_id=r.measurement_id,rpt_id=r.rpt_id,
                source_row=r.source_row_start+k,timestamp_s=r.timestamp_start_s+k,
                voltage_v=999. if r.step_index in [98,108] else 3.8,
                current_a=-3.5 if r.step_index in [19,29,233] else 0.,discharge_capacity_ah=k*.1))
    pd.DataFrame(traces).to_csv(cell/'traces.csv',index=False)
    (comparison/'cell_78.json').write_text(json.dumps(dict(source_sha256=sha,reference_measurement_id=6,
        results=[dict(rpt_id=0,measurement_id=6,labels=dict(values=[0,0,0]))])))
    (baseline/'cell_78.json').write_text(json.dumps(dict(source_sha256=sha,results=[dict(rpt_id=0,
        labels_using_same_rpt_rest_reference=dict(values=[0,0,0]))])))
    before={p.name:p.read_bytes() for p in cell.iterdir()}
    calls=[]
    def fit(q,v):
        assert max(v)<10  # hidden C/20 sentinel must not enter fitting
        calls.append(len(q))
        return dict(accepted=True,lithium_inventory_ah=4.,q_ne_ah=5.,q_pe_ah=5.,rmse_v=.01)
    monkeypatch.setattr(pilot,'fit_curve',fit)
    monkeypatch.setattr(pilot,'fit_pulse_relaxation',lambda *a,**kw:dict(
        numerically_identifiable=True,r0_ohm=.02,r1_ohm=.04,tau_s=30.))
    original_read=Path.read_text
    def read(path,*args,**kwargs):
        if path.parent in [comparison,baseline]:assert len(calls)==2
        return original_read(path,*args,**kwargs)
    monkeypatch.setattr(Path,'read_text',read)
    pilot.run_cell(cell,output,comparison,baseline)
    assert {p.name:p.read_bytes() for p in cell.iterdir()}==before
    result=json.loads((output/'cell_78.json').read_text())
    assert result['publication_authorized'] is False
    assert result['results'][0]['reference_matches_c20']
