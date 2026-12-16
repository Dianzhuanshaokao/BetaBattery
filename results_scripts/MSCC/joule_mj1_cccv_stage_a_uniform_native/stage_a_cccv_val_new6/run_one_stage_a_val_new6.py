#!/usr/bin/env python
"""Run one registered native CCCV segment for the val_new6 manifest."""
import sys

import scripts.joule_mj1_cccv_uniform_native as implementation

_original_attempt_id = implementation._attempt_id
implementation._attempt_id = lambda value: (
    value if value == "stage_a_cccv_val_new6" else _original_attempt_id(value)
)
raise SystemExit(implementation.main())
