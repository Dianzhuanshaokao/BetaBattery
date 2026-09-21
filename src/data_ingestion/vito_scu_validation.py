"""ECU input mask for SCU-equivalent trials; C/20 is comparison-only."""
import numpy as np


def ecu_validation_inventory(measurements):
    records=[]
    ecu=measurements[measurements.phase.eq('ECU') & measurements.rpt_id.notna()]
    for rpt, block in ecu.groupby('rpt_id',sort=False):
        # Two nominal CC/CV cycles and the pulse/rest blocks, not DST/rate tests.
        selected=block[block.step_index.between(16,30) | block.step_index.between(155,300)]
        c20=block[block.step_index.isin([98,108])]
        records.append(dict(rpt_id=int(rpt),
            input_measurement_ids=selected.measurement_id.astype(int).tolist(),
            comparison_c20_measurement_ids=c20.measurement_id.astype(int).tolist(),
            nominal_cc_count=int(block.step_index.isin([19,29]).sum()),
            charge_pulse_count=int(block.step_index.isin(range(156,223,6)).sum()),
            discharge_pulse_count=int(block.step_index.isin(range(233,300,6)).sum()),
            input_row_count=int(selected.row_count.sum()),publication_authorized=False))
    return records


def select_input_traces(traces, measurements, record):
    selected=traces[traces.measurement_id.isin(record['input_measurement_ids'])].copy()
    if not selected.rpt_id.eq(record['rpt_id']).all():
        raise ValueError('input trace belongs to another RPT')
    for mid in record['input_measurement_ids']:
        run=measurements[measurements.measurement_id.eq(mid)].iloc[0]
        rows=selected[selected.measurement_id.eq(mid)].source_row.to_numpy()
        expected=np.arange(int(run.source_row_start),int(run.source_row_end)+1)
        if not np.array_equal(rows,expected):
            raise ValueError('input source rows missing, duplicated or out of order')
    return selected
