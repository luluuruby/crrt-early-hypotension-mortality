from __future__ import annotations

import argparse
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from lifelines import CoxPHFitter
from statsmodels.tools.sm_exceptions import ConvergenceWarning


OUTCOME = "day_28_mortality"
DURATION = "duration_days_from_landmark"
EVENT = "event_28d_after_landmark"
EXPOSURE = "pattern_low65_hourly"
TERMS = ["pattern_low65_1", "pattern_low65_2"]

MODEL1_COVARS = ["age", "gender_male", "charlson_comorbidity_index"]
MODEL2_COVARS = MODEL1_COVARS + [
    "invasive_ventilation_pre_t0",
    "sepsis_flag",
    "lactate_pre_t0",
    "ph_pre_t0",
    "creatinine_pre_t0",
    "urine_output_pre_t0_24h",
    "sofa_pre_t0",
]
MODEL3_COVARS = MODEL2_COVARS + [
    "baseline_map_last",
    "baseline_min_map_pre1h",
    "baseline_vasopressor_use",
    "baseline_max_norepinephrine_dose_pre_t0_6h",
]

EXPECTED_N = 2034
EXPECTED_EVENTS = 1126
EXPECTED_GROUP_COUNTS = {0: 924, 1: 401, 2: 709}
EXPECTED_SOFA_MISSING = 9
SEED = 20260708
N_DRAWS = 5000


@dataclass
class FitResult:
    model: object
    data: pd.DataFrame
    design: pd.DataFrame
    outcome: str

    @property
    def n(self) -> int:
        return int(len(self.data))

    @property
    def events(self) -> int:
        return int(self.data[self.outcome].sum())


def p_display(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def expit(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = np.empty_like(values)
    positive = values >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    out[~positive] = exp_values / (1.0 + exp_values)
    return out


def stabilize_covariance(covariance: pd.DataFrame) -> np.ndarray:
    matrix = covariance.to_numpy(dtype=float)
    matrix = (matrix + matrix.T) / 2.0
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    eigenvalues = np.maximum(eigenvalues, 1e-10)
    return (eigenvectors * eigenvalues) @ eigenvectors.T


def validate_input(raw: pd.DataFrame) -> pd.DataFrame:
    required = [EXPOSURE, OUTCOME, DURATION, EVENT, *MODEL3_COVARS]
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    data = raw[required].copy()
    for column in required:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if len(data) != EXPECTED_N:
        raise ValueError(f"Expected {EXPECTED_N} rows; observed {len(data)}")
    if data[OUTCOME].isna().any() or int(data[OUTCOME].sum()) != EXPECTED_EVENTS:
        raise ValueError(
            f"Expected {EXPECTED_EVENTS} deaths; observed {data[OUTCOME].sum()}"
        )

    observed_groups = data[EXPOSURE].value_counts().sort_index().to_dict()
    observed_groups = {int(key): int(value) for key, value in observed_groups.items()}
    if observed_groups != EXPECTED_GROUP_COUNTS:
        raise ValueError(
            f"Exposure counts do not match the frozen cohort: {observed_groups}"
        )

    sofa_missing = int(data["sofa_pre_t0"].isna().sum())
    if sofa_missing != EXPECTED_SOFA_MISSING:
        raise ValueError(
            "Strict pre-initiation SOFA missingness does not match the frozen cohort: "
            f"expected {EXPECTED_SOFA_MISSING}, observed {sofa_missing}"
        )

    data["pattern_low65_1"] = (data[EXPOSURE] == 1).astype(int)
    data["pattern_low65_2"] = (data[EXPOSURE] == 2).astype(int)
    return data


def design_matrix(
    data: pd.DataFrame,
    outcome: str,
    covariates: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = [outcome, *TERMS, *covariates]
    work = data[columns].copy().dropna(subset=[outcome, *TERMS])
    design = work[[*TERMS, *covariates]].copy()

    for column in covariates:
        if design[column].isna().any():
            design[f"{column}_missing"] = design[column].isna().astype(int)
            design[column] = design[column].fillna(design[column].median())

    constant_columns = [
        column
        for column in design.columns
        if column not in TERMS and design[column].nunique(dropna=False) <= 1
    ]
    if constant_columns:
        design = design.drop(columns=constant_columns)
    return work, sm.add_constant(design, has_constant="add")


def full_rank_design(
    design: pd.DataFrame, protected: list[str]
) -> pd.DataFrame:
    keep: list[str] = []
    rank = 0
    for column in design.columns:
        candidate = keep + [column]
        candidate_rank = int(
            np.linalg.matrix_rank(design[candidate].to_numpy(dtype=float))
        )
        if candidate_rank > rank:
            keep.append(column)
            rank = candidate_rank
        elif column in protected:
            raise np.linalg.LinAlgError(f"Required term is rank redundant: {column}")
    return design[keep].copy()


def fit_logistic(data: pd.DataFrame) -> FitResult:
    work, design = design_matrix(data, OUTCOME, MODEL3_COVARS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model = sm.GLM(
            work[OUTCOME].astype(int), design, family=sm.families.Binomial()
        ).fit(maxiter=200, disp=0)
    return FitResult(model, work, design, OUTCOME)


def adjusted_marginal_risks(data: pd.DataFrame) -> pd.DataFrame:
    fit = fit_logistic(data)
    parameters = fit.model.params.reindex(fit.design.columns)
    covariance = fit.model.cov_params().reindex(
        index=fit.design.columns, columns=fit.design.columns
    )
    rng = np.random.default_rng(SEED)
    draws = rng.multivariate_normal(
        parameters.to_numpy(dtype=float),
        stabilize_covariance(covariance),
        size=N_DRAWS,
        check_valid="ignore",
    )

    labels = {
        0: "No MAP below 65 mmHg",
        1: "Transient MAP below 65 mmHg",
        2: "Recurrent MAP below 65 mmHg",
    }
    settings = {0: (0, 0), 1: (1, 0), 2: (0, 1)}
    point_risks: dict[int, float] = {}
    sampled_risks: dict[int, np.ndarray] = {}

    for group, (transient, recurrent) in settings.items():
        design = fit.design.copy()
        design["pattern_low65_1"] = transient
        design["pattern_low65_2"] = recurrent
        point_risks[group] = float(np.mean(fit.model.predict(design)))
        sampled_risks[group] = expit(
            design.to_numpy(dtype=float) @ draws.T
        ).mean(axis=0)

    rows: list[dict[str, object]] = []
    for group in (0, 1, 2):
        risk = point_risks[group]
        risk_ci = np.percentile(sampled_risks[group], [2.5, 97.5])
        if group == 0:
            risk_difference = 0.0
            difference_ci = np.array([0.0, 0.0])
        else:
            differences = sampled_risks[group] - sampled_risks[0]
            risk_difference = risk - point_risks[0]
            difference_ci = np.percentile(differences, [2.5, 97.5])
        rows.append(
            {
                "exposure_group": labels[group],
                "n": int((data[EXPOSURE] == group).sum()),
                "events": int(data.loc[data[EXPOSURE] == group, OUTCOME].sum()),
                "adjusted_risk_percent": risk * 100.0,
                "risk_ci_lower_percent": float(risk_ci[0] * 100.0),
                "risk_ci_upper_percent": float(risk_ci[1] * 100.0),
                "risk_difference_percentage_points": risk_difference * 100.0,
                "difference_ci_lower": float(difference_ci[0] * 100.0),
                "difference_ci_upper": float(difference_ci[1] * 100.0),
            }
        )
    return pd.DataFrame(rows)


def modified_poisson(data: pd.DataFrame) -> pd.DataFrame:
    work, design = design_matrix(data, OUTCOME, MODEL3_COVARS)
    design = full_rank_design(design, ["const", *TERMS])
    model = sm.GLM(
        work[OUTCOME].astype(int), design, family=sm.families.Poisson()
    ).fit(maxiter=200, cov_type="HC0")
    confidence = model.conf_int()
    labels = {
        "pattern_low65_1": "Transient versus no MAP below 65 mmHg",
        "pattern_low65_2": "Recurrent versus no MAP below 65 mmHg",
    }
    rows = []
    for term in TERMS:
        rows.append(
            {
                "contrast": labels[term],
                "n": len(work),
                "events": int(work[OUTCOME].sum()),
                "risk_ratio": math.exp(float(model.params[term])),
                "ci_lower": math.exp(float(confidence.loc[term, 0])),
                "ci_upper": math.exp(float(confidence.loc[term, 1])),
                "p_value": float(model.pvalues[term]),
                "p_value_display": p_display(float(model.pvalues[term])),
            }
        )
    return pd.DataFrame(rows)


def fit_cox(data: pd.DataFrame, covariates: list[str]) -> FitResult:
    columns = [DURATION, EVENT, *TERMS, *covariates]
    work = data[columns].copy().dropna(subset=[DURATION, EVENT, *TERMS])
    design = work.copy()
    for column in covariates:
        if design[column].isna().any():
            design[column] = design[column].fillna(design[column].median())
    constant_columns = [
        column
        for column in covariates
        if design[column].nunique(dropna=False) <= 1
    ]
    if constant_columns:
        design = design.drop(columns=constant_columns)
    model = CoxPHFitter()
    model.fit(design, duration_col=DURATION, event_col=EVENT, show_progress=False)
    return FitResult(model, work.loc[design.index], design, EVENT)


def cox_models(data: pd.DataFrame) -> pd.DataFrame:
    specifications = [
        ("Unadjusted", []),
        ("Demographic adjustment", MODEL1_COVARS),
        ("Clinical adjustment", MODEL2_COVARS),
        ("Fully adjusted", MODEL3_COVARS),
    ]
    labels = {
        "pattern_low65_1": "Transient versus no MAP below 65 mmHg",
        "pattern_low65_2": "Recurrent versus no MAP below 65 mmHg",
    }
    rows = []
    for model_name, covariates in specifications:
        fit = fit_cox(data, covariates)
        for term in TERMS:
            summary = fit.model.summary.loc[term]
            rows.append(
                {
                    "model": model_name,
                    "contrast": labels[term],
                    "n": fit.n,
                    "events": fit.events,
                    "hazard_ratio": float(summary["exp(coef)"]),
                    "ci_lower": float(summary["exp(coef) lower 95%"]),
                    "ci_upper": float(summary["exp(coef) upper 95%"]),
                    "p_value": float(summary["p"]),
                    "p_value_display": p_display(float(summary["p"])),
                }
            )
    return pd.DataFrame(rows)


def piecewise_cox(data: pd.DataFrame, split_day: float = 6.75) -> pd.DataFrame:
    early = data.copy()
    early[EVENT] = ((early[EVENT] == 1) & (early[DURATION] <= split_day)).astype(int)
    early[DURATION] = np.minimum(early[DURATION], split_day).clip(
        lower=1.0 / 1440.0
    )

    late = data.loc[data[DURATION] > split_day].copy()
    late[EVENT] = ((late[EVENT] == 1) & (late[DURATION] > split_day)).astype(int)
    late[DURATION] = (late[DURATION] - split_day).clip(lower=1.0 / 1440.0)

    intervals = [
        ("6-hour landmark to day 7 after T0", fit_cox(early, MODEL3_COVARS)),
        ("day 7 to day 28 after T0", fit_cox(late, MODEL3_COVARS)),
    ]
    labels = {
        "pattern_low65_1": "Transient versus no MAP below 65 mmHg",
        "pattern_low65_2": "Recurrent versus no MAP below 65 mmHg",
    }
    rows = []
    for interval, fit in intervals:
        for term in TERMS:
            summary = fit.model.summary.loc[term]
            rows.append(
                {
                    "interval": interval,
                    "contrast": labels[term],
                    "n": fit.n,
                    "events": fit.events,
                    "hazard_ratio": float(summary["exp(coef)"]),
                    "ci_lower": float(summary["exp(coef) lower 95%"]),
                    "ci_upper": float(summary["exp(coef) upper 95%"]),
                    "p_value": float(summary["p"]),
                    "p_value_display": p_display(float(summary["p"])),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the final CRRT early-hypotension statistical analyses."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", default=Path("reproduced_results"), type=Path)
    args = parser.parse_args()

    data = validate_input(pd.read_csv(args.input))
    args.output.mkdir(parents=True, exist_ok=True)

    adjusted_marginal_risks(data).to_csv(
        args.output / "adjusted_marginal_risks.csv", index=False
    )
    modified_poisson(data).to_csv(
        args.output / "modified_poisson.csv", index=False
    )
    cox_models(data).to_csv(args.output / "cox_models.csv", index=False)
    piecewise_cox(data).to_csv(args.output / "piecewise_cox.csv", index=False)

    print(f"PASS: validated {len(data)} rows and reproduced the final model outputs")


if __name__ == "__main__":
    main()
