"""Explicitly reviewed campaign links, never automatic RPT/state merging."""
from copy import deepcopy
import json
from pathlib import Path


def reviewed_groups(measurements, cell_id, source_sha256, *, records=None):
    if records is None:
        path = Path(__file__).resolve().parents[2] / 'data/VITO_MJ1/manifests/diagnostic_groups.json'
        records = json.loads(path.read_text())['records']
    result = []
    for record in records:
        if record['cell_id'] != cell_id or record['source_sha256'] != source_sha256:
            continue
        for segment in record['segments']:
            block = measurements[measurements.rpt_id.eq(segment['rpt_id'])]
            if (block.empty or not block.phase.eq(segment['phase']).all()
                    or block.source_row_start.min() != segment['source_row_start']
                    or block.source_row_end.max() != segment['source_row_end']):
                raise ValueError('reviewed diagnostic boundary no longer matches measurements')
            ordered = block.sort_values('source_row_start')
            for key, column, index in [('timestamp_start', 'source_timestamp_start', 0),
                                       ('timestamp_end', 'source_timestamp_end', -1)]:
                if key in segment and ordered[column].iloc[index] != segment[key]:
                    raise ValueError('reviewed diagnostic boundary timestamp changed')
        group = deepcopy(record)
        group.update(interpretation='same_diagnostic_campaign',
                     approval='user_confirmed', label_transfer_allowed=False,
                     same_state_assumed=False)
        result.append(group)
    return result
