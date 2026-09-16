# Task 1 report — VITO MJ1 schema-v2 and source manifest

## Files changed

- `.gitignore`: kept the existing broad `data/**` protection, while allowing the versioned `data/LG_MJ1/manifests/` JSON and SHA-256 sidecar contracts.
- `data/LG_MJ1/manifests/schema_v2.json`: added schema version `2`, artifact paths/formats, the `(1, 100)` float32 observation contract, and canonical typed/unit-bearing columns for summaries, traces, and observation curves.
- `data/LG_MJ1/manifests/vito_4tu_2021_source.json`: added the 4TU record DOI/ID, CC BY-NC 4.0 license, processing version, and the ten approved 25°C source files (cells 78, 79, 82, 83, 85, 86, 87, 88, 89, 91) with published names, sizes, and MD5 values.
- `src/data_ingestion/__init__.py` and `src/data_ingestion/vito_manifest.py`: added the small validated source-manifest loader used by downstream download/processing tasks.
- `tests/test_vito_schema_v2.py`: added contract tests for schema artifacts/columns, source scope and checksums, Git ignore exceptions, and selected-cell loader behavior.

## Tests and output summary

TDD RED run (before implementation):

```text
conda run -n pp pytest -q tests/test_vito_schema_v2.py
3 failed (missing schema/manifest and ignore exceptions)
```

TDD GREEN and regression run:

```text
PYTHONPATH=src conda run -n pp pytest -q tests/test_vito_schema_v2.py tests/test_lifecycle_contracts.py
15 passed in 0.06s
```

Additional checks passed: `git diff --check`; legacy `raw/` and `cleaned/` files remain ignored; manifest JSON is explicitly unignored.

## Design decisions

- The active manifest is restricted to the ten 25°C cells required by the plan. 45°C files and Joule/duplicate entries are intentionally absent.
- The source record is identified by the versioned DOI `10.4121/13739296.v1` and repository record ID `13739296`; license metadata is preserved exactly as published (`CC BY-NC 4.0`).
- The loader validates required top-level/file keys, 25°C scope, MD5 shape/hex format, and exact selected-cell coverage. It returns a filtered copy when cell IDs are requested.
- Existing legacy `data/LG_MJ1/raw/` and `data/LG_MJ1/cleaned/` paths were not modified or reclassified.

## Concerns

- The source manifest URLs use the repository API-style file endpoint derived from the published record and filename. Task 2 should confirm the endpoint shape against a live/dry-run download before performing any network transfer; no raw download was attempted in this task.
- The manifest intentionally stores published MD5 and byte size only; downloader-generated local SHA-256 belongs to the later verification/reporting task.

## Fix round 1 (review findings)

- Added negative tests for extra/duplicate cell IDs, incompatible schema/processing versions, and incomplete artifact declarations.
- Tightened `load_source_manifest` to require the exact ten-cell active set, reject duplicates, require manifest `schema_version: "2"` and `processing_version: "schema-v2"`, and compare against the checked-in schema version.
- Added explicit `required_keys` structural declarations for `protocol.json` and `preprocessing_manifest.json`; all eight artifacts now have format/path contracts.

Fix-round verification:

```text
PYTHONPATH=src conda run -n pp pytest -q tests/test_vito_schema_v2.py tests/test_lifecycle_contracts.py
17 passed in 0.05s
```
