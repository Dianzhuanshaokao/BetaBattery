"""Read-only trial extraction of scheduled pre-discharge-pulse rest endpoints."""


def rest_points(measurements, rpt_id, rpt_type, family):
    shift={'cycling':0,'driving_70_90':5,'driving_10_90':13,'driving_power':13}[family]
    offset=0 if rpt_type=='ECU' else 245+shift
    steps=set(range(232+offset,299+offset,6))
    selected=measurements[(measurements.rpt_id==rpt_id)&measurements.step_index.isin(steps)
                          &measurements.current_median_a.abs().le(.01)&measurements.duration_s.ge(299)]
    return selected.sort_values('source_row_end')[[
        'measurement_id','source_row_end','timestamp_end_s','capacity_end_ah','voltage_end_v']].rename(columns={
        'source_row_end':'source_row','timestamp_end_s':'timestamp_s','capacity_end_ah':'capacity_ah',
        'voltage_end_v':'voltage_v'}).reset_index(drop=True)
