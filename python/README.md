# Frozen execution code

This directory preserves the source layout used by the final analysis rather than refactoring the code for presentation. That choice keeps imports, path resolution, model definitions, and execution order auditable against the frozen source chain.

The code contains MIMIC-IV table and field names, including `subject_id`, `hadm_id`, and `stay_id`. Those are permitted schema references. No data file in this repository contains actual values for these identifiers.

The `.codex_deps` directory contains only a marker README so the original project-root discovery logic remains unchanged. Install packages into the active Python environment; no third-party package code is vendored here.

See `docs/analysis_workflow.md` before execution. Scripts may write patient-level intermediates locally; `.gitignore` excludes them, and they must never be committed.
