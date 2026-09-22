"""Lean public columns; rebuild audit views from measured runs, not JSON copies."""
from copy import deepcopy

import numpy as np
import pandas as pd

from data_ingestion.vito_rpt import reconstruct
from data_ingestion.vito_diagnostic_groups import reviewed_groups

LABELS = ['lli_pct','lam_ne_pct','lam_pe_pct']
COLUMNS = dict(
    summary=['rpt_id','rpt_type','timestamp_start_s','rpt_duration_s','interval_days',
             'capacity_ah','soh_pct','capacity_cc_ah','capacity_c20_ah','resistance_ohm'],
    capacity=['measurement_id','rpt_id','step_index','c_rate','source_row_start','source_row_end',
              'duration_s','current_median_a','voltage_start_v','voltage_end_v','capacity_cc_ah'],
    cccv=['cc_measurement_id','cv_measurement_id','rpt_id','c_rate','source_row_start','source_row_end',
          'duration_s','capacity_cc_ah','capacity_cv_increment_ah','capacity_ah'],
    dcir=['measurement_id','rpt_id','direction','baseline_source_row','source_row_start','source_row_end',
          'pulse_duration_s','delta_voltage_v','delta_current_a','resistance_ohm'],
    coverage=['rpt_id','item','expected_count','present_count','missing_steps','invalid_steps'])
KEYS = dict(summary=['rpt_id'],capacity=['measurement_id'],cccv=['cc_measurement_id'],
            dcir=['measurement_id'],coverage=['rpt_id','item'])


def project_tables(tables, metadata):
    """Successful values imply availability; rejected events stay in audit metadata."""
    meta=deepcopy(metadata)
    meta['columns_layout']='lean'
    meta['cell_id']=int(tables['summary'].cell_id.iloc[0])
    meta['rejected_events']={}
    preprocessing=meta.get('preprocessing',{})
    meta['diagnostic_groups']=reviewed_groups(tables['measurements'], meta['cell_id'],
                                             preprocessing.get('source_sha256'))
    preprocessing.pop('dva_status',None)
    preprocessing.pop('lli_lam_status',None)
    preprocessing['lli_lam_source']='independent_experimental_DVA'
    meta.setdefault('dva',dict(method='fixed_MJ1_OCP_and_C20',requires_sbi=False,
                              publication_authorized=False,reason='trial_review_before_publication'))
    projected={'measurements':tables['measurements'].copy()}
    for key, columns in COLUMNS.items():
        frame=tables[key]
        if key in ('capacity','cccv','dcir'):
            rejected=frame[frame.quality_status.ne('valid')]
            meta['rejected_events'][key]=rejected[KEYS[key]+['rejection_reason']].where(pd.notna(rejected),None).to_dict('records')
            frame=frame[frame.quality_status.eq('valid')]
        columns=list(columns)
        if key=='summary' and frame[LABELS].notna().any().any():
            columns+=LABELS
        projected[key]=frame[columns].reset_index(drop=True)
    # These are cell-level rules/reference context, not repeated data columns.
    meta['diagnostic_reference']=dict(kind='first_observed_not_proven_bol',
        main_capacity_boundary='CC+CV',cc_capacity_boundary='CC',
        main_capacity_ah=_first_finite(tables['summary'].capacity_ah))
    return projected,meta


def _first_finite(values):
    values=values.dropna()
    return float(values.iloc[0]) if len(values) else None


def expand_tables(stored, metadata):
    """Compatibility/audit view. Stored numerical values are never overwritten.

    Derived counters, source ranges, fixed descriptors and qualification are
    reconstructed from the unchanged measured run inventory. This avoids saving
    redundant full rows in metadata. Changed qualification requires re-cleaning.
    """
    full=reconstruct(stored['measurements'],family=metadata['protocol']['family'],cell_id=metadata['cell_id'])
    for key, keys in KEYS.items():
        actual=stored[key].set_index(keys)
        if not actual.index.is_unique:
            raise ValueError(f'duplicate {key} identifiers')
        expected=full[key]
        selected=expected[expected.quality_status.eq('valid')] if 'quality_status' in expected else expected
        if set(actual.index)!=set(selected.set_index(keys).index):
            raise ValueError(f'{key} records no longer match measurement qualification')
        expanded=expected.set_index(keys)
        for column in actual:
            if column not in expanded:
                expanded[column]=np.nan
            if pd.api.types.is_string_dtype(expanded[column].dtype):
                expanded[column]=expanded[column].astype(object)
            expanded.loc[actual.index,column]=actual[column]
        full[key]=expanded.reset_index()[expected.columns.tolist()+[c for c in actual if c not in expected]].replace('',np.nan)
    # A published CC value must also be the value used by the SBI view.
    good=full['capacity'].quality_status.eq('valid')
    full['capacity'].loc[good,'capacity_ah']=full['capacity'].loc[good,'capacity_cc_ah']
    return full
