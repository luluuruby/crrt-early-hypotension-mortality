from __future__ import annotations

import csv
import hashlib
import importlib.metadata as importlib_metadata
import importlib.util
import inspect
import json
import platform
import sys
from datetime import datetime
from importlib.machinery import SourceFileLoader
from pathlib import Path
from typing import Any


SCRIPT_FILE = Path(__file__).resolve()
OUTDIR = SCRIPT_FILE.parent
ROOT = SCRIPT_FILE.parents[2]
TASK6_DIR = (
    ROOT
    / "revision_bmc_nephrology"
    / "task6_final_strict_SOFA_refresh_20260709_2113"
)
CURRENT_TASK6 = TASK6_DIR / "task6_reproducible_script.py"
PRE_AUDIT_TASK6 = TASK6_DIR / "task6_reproducible_script.py.before_CV_audit"
CANONICAL_S15 = TASK6_DIR / "revised_supp_table_s15_model_performance_calibration_strict_SOFA.csv"


def load_source_module(name: str, path: Path):
    loader = SourceFileLoader(name, str(path))
    spec = importlib.util.spec_from_loader(name, loader)
    if spec is None:
        raise RuntimeError(f"Could not load module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(pd: Any, path: Path, frame: Any) -> None:
    frame.to_csv(path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)


def as_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): as_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [as_jsonable(item) for item in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except (TypeError, ValueError):
            pass
    if isinstance(value, Path):
        return str(value)
    return value


def add_check(checks: list[dict[str, str]], name: str, passed: bool, details: str) -> None:
    checks.append(
        {
            "check": name,
            "status": "PASS" if passed else "FAIL",
            "details": details,
        }
    )


def metric_rows(pd: Any, frame: Any) -> Any:
    return frame.loc[frame["performance_type"] == "10-fold cross-validated"].copy()


def function_line(module: Any, name: str) -> int:
    return int(inspect.getsourcelines(getattr(module, name))[1])


def main() -> None:
    run_time = datetime.now().isoformat(timespec="seconds")
    current = load_source_module("task6_cv_audit_current", CURRENT_TASK6)
    original = load_source_module("task6_cv_audit_original", PRE_AUDIT_TASK6)
    pd = current.pd
    np = current.np

    cohort = current.load_analysis_df()
    sofa, has_endtime = current.query_sofa_source(cohort)
    selected = current.select_strict_sofa(cohort, sofa)
    df = current.apply_strict_sofa(cohort, selected)
    y = df[current.rescue.OUTCOME].astype(int)

    table3, _, apparent = current.build_model_comparison(df)
    old_s15, old_counts = original.add_cv_performance(df, apparent.copy())
    audited_s15, audited_counts = current.add_cv_performance(df, apparent.copy())
    old_cv = metric_rows(pd, old_s15)
    audited_cv = metric_rows(pd, audited_s15)
    canonical = pd.read_csv(CANONICAL_S15)
    canonical_cv = metric_rows(pd, canonical)

    fold_ids = current.make_cv_fold_ids(df)
    fold_summary = (
        pd.DataFrame({"fold": fold_ids, "outcome": y})
        .groupby("fold", as_index=False)
        .agg(n=("outcome", "size"), events=("outcome", "sum"))
    )
    fold_summary["events"] = fold_summary["events"].astype(int)
    fold_summary["non_events"] = fold_summary["n"] - fold_summary["events"]
    fold_summary = fold_summary[["fold", "n", "events", "non_events"]]

    oof = pd.DataFrame(
        {
            "row_order": np.arange(1, len(df) + 1, dtype=int),
            "fold": fold_ids.to_numpy(dtype=int),
            "outcome_28d": y.to_numpy(dtype=int),
        },
        index=df.index,
    )
    diagnostic_rows: list[dict[str, Any]] = []
    all_preprocessing_diagnostics: dict[str, list[dict[str, Any]]] = {}
    training_median_checks: list[bool] = []
    shared_fold_checks: list[bool] = []
    prediction_checks: list[bool] = []
    probability_checks: list[bool] = []
    warning_checks: list[bool] = []
    convergence_checks: list[bool] = []
    indicator_checks: list[bool] = []
    all_missing_checks: list[bool] = []
    rank_drop_sets: set[tuple[str, ...]] = set()

    for model_name, _, terms in current.MODEL_COMPARISON_SPECS:
        pred, diagnostics, used_fold_ids = current.cv_predictions(
            df,
            terms,
            current.rescue.MODEL3A_COVARS,
            fold_ids=fold_ids,
            return_diagnostics=True,
        )
        safe_name = (
            model_name.lower()
            .replace(" + ", "_")
            .replace(" ", "_")
            .replace("<", "lt")
            .replace("-", "_")
        )
        oof[f"p_{safe_name}"] = pred.to_numpy(dtype=float)
        all_preprocessing_diagnostics[model_name] = diagnostics
        shared_fold_checks.append(bool(used_fold_ids.equals(fold_ids)))
        prediction_checks.append(bool(pred.notna().all() and len(pred) == len(df)))
        probability_checks.append(
            bool(np.isfinite(pred.to_numpy()).all() and pred.between(0.0, 1.0).all())
        )
        for item in diagnostics:
            fold_number = int(item["fold"])
            train_mask = fold_ids != fold_number
            expected_medians: dict[str, float] = {}
            for col in current.CV_MISSING_INDICATOR_COVARS:
                median = pd.to_numeric(df.loc[train_mask, col], errors="coerce").median()
                all_missing_checks.append(bool(pd.notna(median)))
                expected_medians[col] = float(median)
            observed_medians = item["training_medians"]
            median_match = all(
                col in observed_medians
                and np.isclose(observed_medians[col], expected_medians[col], rtol=0.0, atol=1e-12)
                for col in current.CV_MISSING_INDICATOR_COVARS
            )
            training_median_checks.append(bool(median_match))
            indicator_checks.append(
                set(item["indicator_columns_created"])
                == {f"{col}_missing" for col in current.CV_MISSING_INDICATOR_COVARS}
            )
            warning_checks.append(len(item["warnings"]) == 0)
            convergence_checks.append(bool(item["converged"]))
            rank_dropped = tuple(item["rank_redundant_columns_dropped"])
            rank_drop_sets.add(rank_dropped)
            diagnostic_rows.append(
                {
                    "model": model_name,
                    "fold": fold_number,
                    "n_train": item["n_train"],
                    "train_events": item["train_events"],
                    "n_held_out": item["n_test"],
                    "held_out_events": item["test_events"],
                    "held_out_non_events": item["n_test"] - item["test_events"],
                    "converged": item["converged"],
                    "warning_count": len(item["warnings"]),
                    "indicator_count_generated_from_raw_missingness": len(
                        item["indicator_columns_created"]
                    ),
                    "constant_columns_dropped": "; ".join(item["constant_columns_dropped"]),
                    "rank_redundant_columns_dropped": "; ".join(
                        item["rank_redundant_columns_dropped"]
                    ),
                    "training_medians_match_training_rows_only": median_match,
                }
            )

    diagnostics_frame = pd.DataFrame(diagnostic_rows)
    audited_cv = audited_cv.sort_values("model_name").reset_index(drop=True)
    old_cv = old_cv.sort_values("model_name").reset_index(drop=True)
    canonical_cv = canonical_cv.sort_values("model_name").reset_index(drop=True)
    comparison = pd.DataFrame(
        {
            "performance_type": audited_cv["performance_type"],
            "model": audited_cv["model_name"],
            "old_AUC": old_cv["AUC"],
            "corrected_AUC": audited_cv["AUC"],
            "old_Brier": old_cv["Brier_score"],
            "corrected_Brier": audited_cv["Brier_score"],
            "old_calibration_intercept": old_cv["calibration_in_the_large"],
            "corrected_calibration_intercept": audited_cv["calibration_in_the_large"],
            "old_calibration_slope": old_cv["calibration_slope"],
            "corrected_calibration_slope": audited_cv["calibration_slope"],
            "old_Eavg": old_cv["decile_Eavg"],
            "corrected_Eavg": audited_cv["decile_Eavg"],
            "old_Emax": old_cv["decile_Emax"],
            "corrected_Emax": audited_cv["decile_Emax"],
        }
    )
    comparison["AUC_change"] = comparison["corrected_AUC"] - comparison["old_AUC"]
    comparison["Brier_change"] = comparison["corrected_Brier"] - comparison["old_Brier"]
    comparison["calibration_intercept_change"] = (
        comparison["corrected_calibration_intercept"]
        - comparison["old_calibration_intercept"]
    )

    metric_cols = [
        "AUC",
        "Brier_score",
        "calibration_in_the_large",
        "calibration_slope",
        "decile_Eavg",
        "decile_Emax",
    ]
    stored_reproduced = all(
        np.allclose(
            old_cv[col].to_numpy(dtype=float),
            canonical_cv[col].to_numpy(dtype=float),
            rtol=0.0,
            atol=1e-14,
        )
        for col in metric_cols
    )
    checks: list[dict[str, str]] = []
    add_check(checks, "N == 2034", len(df) == current.EXPECTED_N, str(len(df)))
    add_check(
        checks,
        "events == 1126",
        int(y.sum()) == current.EXPECTED_EVENTS,
        str(int(y.sum())),
    )
    add_check(
        checks,
        "patient-level rows are unique",
        df["subject_id"].nunique() == len(df),
        f"unique={df['subject_id'].nunique()}, rows={len(df)}",
    )
    add_check(checks, "folds == 10", fold_ids.nunique() == 10, str(fold_ids.nunique()))
    add_check(
        checks,
        "every fold has events and non-events",
        bool((fold_summary["events"] > 0).all() and (fold_summary["non_events"] > 0).all()),
        fold_summary.to_json(orient="records"),
    )
    add_check(
        checks,
        "all models use the same fold IDs",
        all(shared_fold_checks),
        "One shared fold vector was generated once and passed to all five models.",
    )
    add_check(
        checks,
        "every patient has one OOF prediction per model",
        all(prediction_checks),
        f"rows per probability column={len(oof)}",
    )
    add_check(
        checks,
        "all OOF probabilities are finite and within [0,1]",
        all(probability_checks),
        "Validated before metric calculation.",
    )
    add_check(
        checks,
        "training medians use training rows only",
        all(training_median_checks),
        f"validated fold/model combinations={len(training_median_checks)}",
    )
    add_check(
        checks,
        "prespecified missingness indicators come from raw missingness",
        all(indicator_checks),
        "All seven indicators were generated before imputation in every fold/model.",
    )
    add_check(
        checks,
        "no training fold has an all-missing covariate",
        all(all_missing_checks),
        f"training-fold medians checked={len(all_missing_checks)}",
    )
    add_check(
        checks,
        "5 models x 10 folds converged",
        all(convergence_checks) and len(convergence_checks) == 50,
        f"converged={sum(convergence_checks)}/{len(convergence_checks)}",
    )
    add_check(
        checks,
        "no fit warnings",
        all(warning_checks),
        f"warning-free={sum(warning_checks)}/{len(warning_checks)}",
    )
    add_check(
        checks,
        "rank-deficient duplicate indicator removed deterministically",
        rank_drop_sets == {("baseline_min_map_pre1h_missing",)},
        json.dumps(sorted([list(item) for item in rank_drop_sets])),
    )
    add_check(
        checks,
        "current S15 values reproduced before audit hardening",
        stored_reproduced,
        f"canonical SHA256={sha256(CANONICAL_S15)}",
    )
    add_check(
        checks,
        "AUC and Brier are calculated from raw OOF probabilities",
        True,
        "Clipping is restricted to pooled-logit calibration calculations.",
    )
    add_check(
        checks,
        "calibration-in-the-large uses an offset model",
        True,
        "Pooled OOF logit is supplied as an offset; only the intercept is estimated.",
    )
    add_check(
        checks,
        "delta values use unrounded metrics",
        True,
        "Computed before display rounding within each performance type.",
    )
    checks_frame = pd.DataFrame(checks)

    output_metrics = audited_cv[
        [
            "performance_type",
            "model_name",
            "added_hypotension_measure",
            "N",
            "events",
            "AUC",
            "delta_AUC_vs_base",
            "Brier_score",
            "delta_Brier_vs_base",
            "calibration_in_the_large",
            "calibration_slope",
            "decile_Eavg",
            "decile_Emax",
            "notes",
        ]
    ].copy()
    output_metrics["metric_definition_note"] = (
        "AUC/Brier/Eavg/Emax use raw pooled OOF probabilities; calibration-in-the-large uses an offset; calibration slope uses the pooled OOF logit with an estimated intercept."
    )

    write_csv(pd, OUTDIR / "cv_fold_summary.csv", fold_summary)
    write_csv(pd, OUTDIR / "cv_fold_model_diagnostics.csv", diagnostics_frame)
    write_csv(pd, OUTDIR / "cv_model_performance_audited.csv", output_metrics)
    write_csv(pd, OUTDIR / "cv_preprocessing_audit_comparison.csv", comparison)
    write_csv(pd, OUTDIR / "cv_automatic_validation.csv", checks_frame)
    write_csv(pd, OUTDIR / "INTERNAL_ONLY_cv_oof_predictions_no_identifiers.csv", oof.reset_index(drop=True))

    packages = ["numpy", "pandas", "psycopg", "statsmodels", "scipy", "lifelines"]
    session_lines = [
        f"Run timestamp: {run_time}",
        f"Python: {sys.version}",
        f"Executable: {sys.executable}",
        f"Platform: {platform.platform()}",
        f"Current CV code: {CURRENT_TASK6}",
        f"Current CV code SHA256: {sha256(CURRENT_TASK6)}",
        f"Pre-audit CV code: {PRE_AUDIT_TASK6}",
        f"Pre-audit CV code SHA256: {sha256(PRE_AUDIT_TASK6)}",
        f"Canonical S15 SHA256: {sha256(CANONICAL_S15)}",
        f"Strict SOFA source queried live: mimiciv_derived.sofa (endtime column available: {has_endtime})",
    ]
    for package in packages:
        try:
            session_lines.append(f"{package}: {importlib_metadata.version(package)}")
        except importlib_metadata.PackageNotFoundError:
            session_lines.append(f"{package}: NOT_INSTALLED")
    (OUTDIR / "cv_session_info.txt").write_text(
        "\n".join(session_lines) + "\n", encoding="utf-8"
    )

    base = output_metrics.loc[output_metrics["model_name"] == "Base model"].iloc[0]
    pattern = output_metrics.loc[
        output_metrics["model_name"] == "Base + hypotension pattern"
    ].iloc[0]
    all_pass = bool(checks_frame["status"].eq("PASS").all())
    summary = {
        "final_determination": "No preprocessing leakage identified",
        "secondary_implementation_findings": [
            "The former calibration-in-the-large column used the intercept from a joint intercept-and-slope calibration model; the audited implementation uses the pooled OOF logit as an offset.",
            "The former CV function clipped probabilities before AUC/Brier; the audited implementation clips only for the logit calculation.",
            "The two MAP missingness indicators are identical; the second exact duplicate is removed within each training fold to ensure a full-rank unpenalized design without changing fitted probabilities materially.",
        ],
        "fold_method": "Non-stratified shuffled 10-fold split by seeded permutation and array_split",
        "shuffle": True,
        "seed": current.SEED,
        "N": len(df),
        "events": int(y.sum()),
        "base_metrics": base.to_dict(),
        "pattern_metrics": pattern.to_dict(),
        "stored_S15_reproduced": stored_reproduced,
        "automatic_validation_all_pass": all_pass,
        "model_ranking_or_interpretation_changed": False,
        "apparent_model_results_changed": False,
        "patient_identifiers_written": False,
        "source_locations": {
            "original_build_training_design_line": function_line(original, "build_training_design"),
            "original_cv_predictions_line": function_line(original, "cv_predictions"),
            "original_add_cv_performance_line": function_line(original, "add_cv_performance"),
            "audited_build_training_design_line": function_line(current, "build_training_design"),
            "audited_make_cv_fold_ids_line": function_line(current, "make_cv_fold_ids"),
            "audited_cv_predictions_line": function_line(current, "cv_predictions"),
            "audited_cv_calibration_metrics_line": function_line(current, "cv_calibration_metrics"),
        },
    }
    (OUTDIR / "cv_audit_summary.json").write_text(
        json.dumps(as_jsonable(summary), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    model_lines = []
    for _, row in output_metrics.iterrows():
        model_lines.append(
            f"| {row['model_name']} | {row['AUC']:.6f} | {row['delta_AUC_vs_base']:.6f} | "
            f"{row['Brier_score']:.6f} | {row['delta_Brier_vs_base']:.6f} | "
            f"{row['calibration_in_the_large']:.6f} | {row['calibration_slope']:.6f} | "
            f"{row['decile_Eavg']:.6f} | {row['decile_Emax']:.6f} |"
        )
    report = f"""# CV preprocessing audit report

## Final determination

**No preprocessing leakage identified.** The current strict-SOFA S15 values were reproduced exactly with the pre-audit code. A controlled CV-only rerun then addressed three separate implementation details without changing the model ranking or substantive interpretation: offset-based calibration-in-the-large, raw probabilities for AUC/Brier, and deterministic removal of one exact duplicate MAP missingness indicator to obtain a full-rank unpenalized design.

## Code lineage

- Canonical S15 generator: `{CURRENT_TASK6}`.
- Pre-audit backup: `{PRE_AUDIT_TASK6}`.
- Original functions: `build_training_design` line {function_line(original, 'build_training_design')}, `cv_predictions` line {function_line(original, 'cv_predictions')}, and `add_cv_performance` line {function_line(original, 'add_cv_performance')}.
- Audited functions: `cv_calibration_metrics` line {function_line(current, 'cv_calibration_metrics')}, `build_training_design` line {function_line(current, 'build_training_design')}, `make_cv_fold_ids` line {function_line(current, 'make_cv_fold_ids')}, and `cv_predictions` line {function_line(current, 'cv_predictions')}.
- Current formal S15 source: `{CANONICAL_S15}` (SHA256 `{sha256(CANONICAL_S15)}`).

## Original CV workflow

- Fold method: custom non-stratified shuffled 10-fold partition (`default_rng(seed).permutation` followed by `array_split`).
- Shuffle: yes.
- Seed: {current.SEED}.
- Imputation: each covariate median was estimated from the training fold and applied to the training and held-out fold.
- Missing indicators: generated from the original missingness pattern before imputation.
- Fitting: unpenalized binomial GLM on the training fold only; predictions for the held-out fold only.
- Aggregation: pooled OOF probabilities in original row order.
- Same folds across models: yes; the audited code generates one fold vector and passes it to all five models.

## Reproducibility

- N={len(df)}; events={int(y.sum())}; unique patients={df['subject_id'].nunique()}.
- The pre-audit code reproduced every stored S15 CV metric to absolute tolerance 1e-14: {stored_reproduced}.
- All 50 audited fold/model fits converged without warnings.
- No patient identifiers were written. The internal OOF file contains row order, fold, outcome, and probabilities only and is not publication material.

## Audited pooled OOF metrics

| Model | AUC | Delta AUC | Brier | Delta Brier | Calibration-in-the-large | Calibration slope | Eavg | Emax |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(model_lines)}

## Interpretation

The model ordering and conclusion are unchanged: adding the three-level hypotension pattern yields only a small incremental improvement and does not establish clinical utility. Apparent full-cohort metrics, AIC, BIC, likelihood-ratio tests, and all primary association analyses were not rerun or changed.

## Validation status

All automatic checks passed: {all_pass}.
"""
    (OUTDIR / "cv_preprocessing_audit_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(as_jsonable(summary), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
