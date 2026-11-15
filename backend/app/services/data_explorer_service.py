"""
Data Explorer & Epidemiological/Econometric Factor Inference Service
(`backend/app/services/data_explorer_service.py`).

Examines aggregate cohort, behavioural, socioeconomic, and academic-calendar factors
that contribute to elevated safeguarding referral volumes using:
  1. `logistic_mle`: Maximum-Likelihood Binary Logistic Regression (Surge Odds Ratios, 95% CIs, Wald z/p, AME)
  2. `binomial_logit`: Grouped Binomial Logit GLM (Per-Learner Referral Log-Odds with overdispersion-robust SEs)
  3. `lasso_l1`: L1-Penalized Sparse Logistic Regression (Automated collinearity pruning + bootstrap CIs)
  4. `negbin_irr`: Overdispersed Negative Binomial Rate GLM with log(Enrolment) offset (Incidence Rate Ratios)

Governance & UK GDPR Guarantee:
  - Operates strictly on anonymised, aggregated cohort-period counts (curriculum-area weeks or
    provision x category months). Never processes, profiles, or scores individual learners.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

from app.features import CURRICULUM_AREA_PROFILES, generate_weekly_safeguarding_panel


@dataclass
class FactorSpec:
    key: str
    label: str
    short_label: str
    domain: str
    unit: str
    is_binary: bool
    description: str


WEEKLY_FACTOR_SPECS: List[FactorSpec] = [
    FactorSpec(
        key="overall_attendance_pct",
        label="Overall Cohort Attendance Rate",
        short_label="Overall Attendance (%)",
        domain="Behavioural & Engagement",
        unit="%",
        is_binary=False,
        description="Weekly aggregate cohort classroom attendance percentage across active enrolments.",
    ),
    FactorSpec(
        key="eng_maths_attendance_pct",
        label="English & Maths Resit Attendance",
        short_label="Eng/Maths Attendance (%)",
        domain="Behavioural & Engagement",
        unit="%",
        is_binary=False,
        description="Weekly GCSE/Functional Skills English & Maths attendance rate — sensitive indicator of early learner disengagement.",
    ),
    FactorSpec(
        key="pastoral_rate_per_1000",
        label="Pastoral / Cause-for-Concern Log Rate",
        short_label="Pastoral Logs (/1k)",
        domain="Behavioural & Engagement",
        unit="per 1k",
        is_binary=False,
        description="Low-level pastoral welfare and fitness-to-study notes per 1,000 learners (lagged t-1 week when causal lag mode is active).",
    ),
    FactorSpec(
        key="bursary_rate_per_1000",
        label="16–19 Bursary Emergency Hardship Rate",
        short_label="Bursary Hardship (/1k)",
        domain="Socioeconomic & Cohort",
        unit="per 1k",
        is_binary=False,
        description="Emergency food, travel, and equipment bursary claims per 1,000 learners (lagged t-1 week when causal lag mode is active).",
    ),
    FactorSpec(
        key="statutory_vulnerability_pct",
        label="Statutory Vulnerability / EHCP Share",
        short_label="Statutory Vuln / EHCP (%)",
        domain="Socioeconomic & Cohort",
        unit="%",
        is_binary=False,
        description="Termly ILR proportion of cohort with EHCP, High Needs, Looked-After, or Care-Experienced status.",
    ),
    FactorSpec(
        key="deprivation_imd_pct",
        label="IMD Deciles 1–3 Deprivation Share",
        short_label="IMD 1–3 Deprivation (%)",
        domain="Socioeconomic & Cohort",
        unit="%",
        is_binary=False,
        description="Proportion of enrolled cohort residing in Index of Multiple Deprivation deciles 1–3 neighbourhoods.",
    ),
    FactorSpec(
        key="provision_16_18_pct",
        label="16–18 Study Programme Learner Share",
        short_label="16–18 Cohort Mix (%)",
        domain="Socioeconomic & Cohort",
        unit="%",
        is_binary=False,
        description="Share of cohort aged 16–18 on full-time EPYP Study Programmes versus 19+ Adult/Apprenticeship routes.",
    ),
    FactorSpec(
        key="is_autumn_transition",
        label="Autumn Induction & Transition Window (Wks 1–6)",
        short_label="Autumn Transition (W1–6)",
        domain="Academic Calendar",
        unit="0/1",
        is_binary=True,
        description="First 6 teaching weeks of the academic year (initial safeguarding disclosures & transition vulnerability).",
    ),
    FactorSpec(
        key="is_post_holiday_week",
        label="Post-Holiday Return Disclosure Week",
        short_label="Post-Holiday Return",
        domain="Academic Calendar",
        unit="0/1",
        is_binary=True,
        description="First teaching week immediately following Winter, Easter, or half-term breaks when domestic/welfare disclosures surface.",
    ),
    FactorSpec(
        key="is_assessment_crunch",
        label="Assessment & Exam Crunch Window",
        short_label="Assessment Crunch",
        domain="Academic Calendar",
        unit="0/1",
        is_binary=True,
        description="Peak coursework deadline and GCSE/vocational exam weeks (November & May–June).",
    ),
    FactorSpec(
        key="is_low_activity_week",
        label="Holiday / Placement Low-Activity Week",
        short_label="Low-Activity / Break",
        domain="Academic Calendar",
        unit="0/1",
        is_binary=True,
        description="Scheduled college break, reading week, or off-campus work placement week reducing on-site disclosures.",
    ),
]


MONTHLY_FACTOR_SPECS: List[FactorSpec] = [
    FactorSpec(
        key="attendance_rate",
        label="Monthly Cohort Attendance Rate",
        short_label="Monthly Attendance (%)",
        domain="Behavioural & Engagement",
        unit="%",
        is_binary=False,
        description="Aggregate monthly learner attendance rate across the provision cohort.",
    ),
    FactorSpec(
        key="teaching_days",
        label="Scheduled Monthly Teaching Days",
        short_label="Teaching Days (days)",
        domain="Academic Calendar",
        unit="days",
        is_binary=False,
        description="Number of scheduled on-campus FE instructional days in the calendar month.",
    ),
    FactorSpec(
        key="lag1_rate_per_1000",
        label="Prior-Month Referral Rate (t-1 Momentum)",
        short_label="Lagged Rate t-1 (/1k)",
        domain="Behavioural & Engagement",
        unit="per 1k",
        is_binary=False,
        description="Safeguarding concern rate per 1,000 learners in the preceding month within the same provision-category slice.",
    ),
    FactorSpec(
        key="enrolled_students_k",
        label="Active Cohort Enrolment Scale",
        short_label="Enrolled Cohort (k)",
        domain="Socioeconomic & Cohort",
        unit="k learners",
        is_binary=False,
        description="Active student headcount (in thousands) within the provision cohort.",
    ),
    FactorSpec(
        key="is_epyp_16_18",
        label="16–18 Study Programme Provision (EPYP)",
        short_label="EPYP 16–18 Provision",
        domain="Socioeconomic & Cohort",
        unit="0/1",
        is_binary=True,
        description="Indicator for 16–18 Education Programmes for Young People (EPYP) relative to Adult & Apprenticeship cohorts.",
    ),
    FactorSpec(
        key="is_mental_health_cat",
        label="Mental Health & Wellbeing Category",
        short_label="Mental Health Category",
        domain="Safeguarding Typology",
        unit="0/1",
        is_binary=True,
        description="Indicator for Mental Health & Wellbeing safeguarding concerns versus other safeguarding categories.",
    ),
    FactorSpec(
        key="is_online_or_exploit_cat",
        label="Online Safety or Exploitation Category",
        short_label="Online / Exploitation",
        domain="Safeguarding Typology",
        unit="0/1",
        is_binary=True,
        description="Indicator for Online Safety or Child/Adult Exploitation concern categories.",
    ),
    FactorSpec(
        key="reporting_change_flag",
        label="Staff Safeguarding Reporting System Upgrade",
        short_label="Reporting System Upgrade",
        domain="Institutional Governance",
        unit="0/1",
        is_binary=True,
        description="Step-change indicator for enhanced staff mandatory safeguarding awareness and digital logging workflow.",
    ),
    FactorSpec(
        key="is_autumn_peak",
        label="Autumn Induction & Settling-In Window (Sep–Nov)",
        short_label="Autumn Peak (Sep–Nov)",
        domain="Academic Calendar",
        unit="0/1",
        is_binary=True,
        description="Autumn term induction and high-identification months (September, October, November).",
    ),
    FactorSpec(
        key="is_january_return",
        label="Post-Winter Break Return Month (January)",
        short_label="January Return",
        domain="Academic Calendar",
        unit="0/1",
        is_binary=True,
        description="January post-winter holiday return month associated with welfare and domestic disclosures.",
    ),
]


MODEL_CATALOG: List[Dict[str, str]] = [
    {
        "id": "logistic_mle",
        "name": "Logistic Regression (MLE Surge Odds Ratios)",
        "short_name": "Logistic Regression (OR)",
        "effect_label": "Odds Ratio (OR)",
        "family": "Binomial Logit (Maximum Likelihood)",
        "description": "Models the log-odds of a cohort-period entering a high safeguarding referral surge regime. Reports exact Wald Odds Ratios, 95% CIs, p-values, and Average Marginal Effects (pp).",
    },
    {
        "id": "binomial_logit",
        "name": "Grouped Binomial Logistic GLM (Per-Learner Event Odds)",
        "short_name": "Grouped Binomial Logit",
        "effect_label": "Per-Learner Odds Ratio",
        "family": "Grouped Binomial GLM (Logit Link, HC3 Robust SE)",
        "description": "Models k safeguarding referrals out of N enrolled students directly as grouped Bernoulli trials with heteroscedasticity-robust standard errors.",
    },
    {
        "id": "lasso_l1",
        "name": "L1-Penalized Sparse Logistic Lasso (Variable Selection)",
        "short_name": "L1 Sparse Logistic Lasso",
        "effect_label": "Shrunk Odds Ratio (OR)",
        "family": "L1-Regularized Logit + Bootstrap CIs",
        "description": "Applies cross-validated L1 sparsity penalty to prune collinear or noisy factors strictly to OR = 1.00 while isolating parsimonious leading indicators.",
    },
    {
        "id": "negbin_irr",
        "name": "Negative Binomial Rate GLM (Incidence Rate Ratios)",
        "short_name": "Negative Binomial (IRR)",
        "effect_label": "Incidence Rate Ratio (IRR)",
        "family": "NB2 Count GLM with log(Enrolment) Offset",
        "description": "Models continuous safeguarding referral counts across all volume levels accounting for overdispersion and active student headcount exposure.",
    },
]


def _bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Compute Benjamini-Hochberg False Discovery Rate q-values."""
    m = len(p_values)
    if m == 0:
        return np.array([], dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    q = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        val = min(prev, float(ranked[i]) * m / float(i + 1))
        q[order[i]] = min(1.0, max(0.0, val))
        prev = q[order[i]]
    return q


def _sig_stars(p_val: float) -> str:
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return "ns"


class DataExplorerService:
    """Builds aggregate cohort-period frames and fits interpretable inferential models."""

    def __init__(self) -> None:
        self._weekly_cache: Optional[pd.DataFrame] = None
        self._result_cache: Dict[str, Dict[str, Any]] = {}

    def _get_weekly_base_df(self) -> pd.DataFrame:
        if self._weekly_cache is None:
            self._weekly_cache = generate_weekly_safeguarding_panel(
                num_academic_years=3,
                start_year=2022,
                seed=42,
                include_collinear_disengagement=True,
            )
        return self._weekly_cache.copy()

    def _prepare_weekly_frame(
        self,
        cohort_filter: str,
        use_lagged_behavioural: bool,
    ) -> Tuple[pd.DataFrame, List[FactorSpec], List[str], bool, str]:
        panel = self._get_weekly_base_df()
        panel = panel.sort_values(["curriculum_area", "week_start"]).reset_index(drop=True)

        # Compute causal t-1 lags per curriculum area
        for col in ("overall_attendance_pct", "eng_maths_attendance_pct", "pastoral_rate_per_1000", "bursary_rate_per_1000"):
            panel[f"{col}_lag1"] = panel.groupby("curriculum_area")[col].shift(1)

        if use_lagged_behavioural:
            panel = panel.dropna(subset=["pastoral_rate_per_1000_lag1"]).reset_index(drop=True)
            panel["overall_attendance_pct"] = panel["overall_attendance_pct_lag1"]
            panel["eng_maths_attendance_pct"] = panel["eng_maths_attendance_pct_lag1"]
            panel["pastoral_rate_per_1000"] = panel["pastoral_rate_per_1000_lag1"]
            panel["bursary_rate_per_1000"] = panel["bursary_rate_per_1000_lag1"]

        available_cohorts = list(CURRICULUM_AREA_PROFILES.keys())
        if cohort_filter and cohort_filter != "All" and cohort_filter in available_cohorts:
            panel = panel[panel["curriculum_area"] == cohort_filter].copy().reset_index(drop=True)

        panel["statutory_vulnerability_pct"] = np.round(panel["statutory_vulnerability_share"] * 100.0, 2)
        panel["deprivation_imd_pct"] = np.round(panel["deprivation_imd_1_3_share"] * 100.0, 2)
        panel["provision_16_18_pct"] = np.round(panel["provision_16_18_ratio"] * 100.0, 2)
        panel["enrolments"] = np.maximum(10, panel["active_enrolments"].astype(int))
        panel["referrals"] = np.maximum(0, panel["referral_count"].astype(int))
        panel["rate_per_1000"] = np.round((panel["referrals"] / panel["enrolments"]) * 1000.0, 3)
        panel["period_label"] = panel["week_start"]
        panel["cohort_label"] = panel["curriculum_area"]

        return (
            panel,
            WEEKLY_FACTOR_SPECS,
            available_cohorts,
            True,
            "SYNTHETIC DEMONSTRATION DATA — UK FE WEEKLY CURRICULUM & BEHAVIOURAL PANEL (AGGREGATE COUNTS ONLY)",
        )

    def _prepare_monthly_frame(
        self,
        cohort_filter: str,
        use_lagged_behavioural: bool,
    ) -> Tuple[pd.DataFrame, List[FactorSpec], List[str], bool, str]:
        from app.services.forecast_service import platform_service

        info, raw_df = platform_service.get_active_dataset_and_df()
        df = raw_df.copy()
        df["dt"] = pd.to_datetime(df["period_start"])
        df = df.sort_values(["provision", "safeguarding_category", "dt"]).reset_index(drop=True)

        df["enrolments"] = np.maximum(10, df["enrolled_students"].astype(int))
        df["referrals"] = np.maximum(0, df["concern_count"].astype(int))
        df["rate_per_1000"] = np.round((df["referrals"] / df["enrolments"]) * 1000.0, 3)
        df["lag1_rate_per_1000"] = (
            df.groupby(["provision", "safeguarding_category"])["rate_per_1000"]
            .shift(1)
            .fillna(df["rate_per_1000"].median())
        )
        if use_lagged_behavioural and "attendance_rate" in df.columns:
            df["attendance_rate"] = (
                df.groupby(["provision", "safeguarding_category"])["attendance_rate"]
                .shift(1)
                .fillna(df["attendance_rate"])
            )

        df["attendance_rate"] = pd.to_numeric(df.get("attendance_rate", 89.2), errors="coerce").fillna(89.2)
        df["teaching_days"] = pd.to_numeric(df.get("teaching_days", 17), errors="coerce").fillna(17.0)
        df["enrolled_students_k"] = np.round(df["enrolments"] / 1000.0, 3)
        df["is_epyp_16_18"] = df["provision"].astype(str).str.upper().str.contains("EPYP|16").astype(int)
        df["is_mental_health_cat"] = df["safeguarding_category"].astype(str).str.lower().str.contains("mental").astype(int)
        df["is_online_or_exploit_cat"] = (
            df["safeguarding_category"].astype(str).str.lower().str.contains("online|exploit").astype(int)
        )
        df["reporting_change_flag"] = pd.to_numeric(df.get("reporting_change_flag", 0), errors="coerce").fillna(0).astype(int)
        months = df["dt"].dt.month
        df["is_autumn_peak"] = months.isin([9, 10, 11]).astype(int)
        df["is_january_return"] = (months == 1).astype(int)
        df["period_label"] = df["dt"].dt.strftime("%b %Y")
        df["cohort_label"] = df["provision"].astype(str) + " • " + df["safeguarding_category"].astype(str)

        available_provisions = sorted(df["provision"].astype(str).unique().tolist())
        if cohort_filter and cohort_filter != "All" and cohort_filter in available_provisions:
            df = df[df["provision"] == cohort_filter].copy().reset_index(drop=True)

        banner = (
            "SYNTHETIC DEMONSTRATION DATA — NOT ACTUAL COLLEGE SAFEGUARDING RECORDS"
            if bool(info.get("is_synthetic", True))
            else "AGGREGATED OPERATIONAL DATA — DECISION-SUPPORT PROTOTYPE (NO INDIVIDUAL STUDENT RECORDS)"
        )
        return df, MONTHLY_FACTOR_SPECS, available_provisions, bool(info.get("is_synthetic", True)), banner

    def analyze_factors(
        self,
        dataset_grain: str = "weekly_panel",
        model_type: str = "logistic_mle",
        surge_quantile: int = 75,
        cohort_filter: str = "All",
        use_lagged_behavioural: bool = True,
    ) -> Dict[str, Any]:
        grain = "monthly_dataset" if dataset_grain == "monthly_dataset" else "weekly_panel"
        m_type = model_type if model_type in {"logistic_mle", "binomial_logit", "lasso_l1", "negbin_irr"} else "logistic_mle"
        q_int = surge_quantile if surge_quantile in {50, 75, 90} else 75

        if grain == "weekly_panel":
            df, specs, cohorts_avail, is_synth, banner = self._prepare_weekly_frame(
                cohort_filter=cohort_filter,
                use_lagged_behavioural=use_lagged_behavioural,
            )
        else:
            df, specs, cohorts_avail, is_synth, banner = self._prepare_monthly_frame(
                cohort_filter=cohort_filter,
                use_lagged_behavioural=use_lagged_behavioural,
            )

        # Filter out any zero-variance factor (e.g., `is_epyp_16_18` when filtering to EPYP only)
        active_specs: List[FactorSpec] = []
        for sp in specs:
            vals = df[sp.key].to_numpy(dtype=float)
            if np.nanstd(vals) > 1e-6:
                active_specs.append(sp)

        y_count = df["referrals"].to_numpy(dtype=float)
        enrol = np.maximum(10.0, df["enrolments"].to_numpy(dtype=float))
        rate_1k = df["rate_per_1000"].to_numpy(dtype=float)

        # Define binary surge threshold at requested percentile of positive/all rates
        thresh_rate = float(np.percentile(rate_1k, q_int))
        if thresh_rate <= 0.0:
            pos_rates = rate_1k[rate_1k > 0]
            thresh_rate = float(np.percentile(pos_rates, 50)) if len(pos_rates) > 0 else 0.5
        y_surge = (rate_1k >= thresh_rate).astype(int)
        # Ensure non-degenerate classes
        if int(np.sum(y_surge)) < 8 or int(np.sum(1 - y_surge)) < 8:
            thresh_rate = float(np.median(rate_1k))
            y_surge = (rate_1k > thresh_rate).astype(int)

        n_obs = len(df)
        f_keys = [sp.key for sp in active_specs]
        X_raw = df[f_keys].to_numpy(dtype=float)

        # Standardize continuous features to 1 SD; keep binary indicators as 0/1
        means = np.zeros(len(active_specs), dtype=float)
        sds = np.ones(len(active_specs), dtype=float)
        X_design = np.zeros_like(X_raw, dtype=float)
        for j, sp in enumerate(active_specs):
            col_v = X_raw[:, j]
            if sp.is_binary:
                means[j] = 0.0
                sds[j] = 1.0
                X_design[:, j] = col_v
            else:
                mu_j = float(np.mean(col_v))
                sd_j = max(float(np.std(col_v, ddof=1)), 1e-6)
                means[j] = mu_j
                sds[j] = sd_j
                X_design[:, j] = (col_v - mu_j) / sd_j

        # Compute VIF diagnostics on X_design (with intercept column at idx 0)
        X_with_const = sm.add_constant(X_design, has_constant="add")
        vifs: List[float] = []
        for j in range(len(active_specs)):
            try:
                v = float(variance_inflation_factor(X_with_const, j + 1))
                vifs.append(round(min(99.9, max(1.0, v)), 2) if np.isfinite(v) else 1.0)
            except Exception:
                vifs.append(1.0)

        # Fit selected inferential model
        (
            betas,
            ses,
            z_stats,
            p_vals,
            ame_pp,
            cov_matrix,
            pseudo_r2,
            llr_pvalue,
            aic_val,
            in_sample_prob,
            dispersion_alpha,
        ) = self._fit_inferential_model(
            m_type=m_type,
            X_with_const=X_with_const,
            X_design=X_design,
            y_surge=y_surge,
            y_count=y_count,
            enrol=enrol,
        )

        # Cross-validated out-of-sample surge probability & ROC/Calibration metrics
        oof_prob = self._compute_cv_probabilities(X_design, y_surge, m_type)
        roc_auc = float(roc_auc_score(y_surge, oof_prob))
        pr_auc = float(average_precision_score(y_surge, oof_prob))
        brier = float(brier_score_loss(y_surge, oof_prob))
        acc_pct = float(np.mean((oof_prob >= 0.5).astype(int) == y_surge) * 100.0)

        fpr, tpr, _ = roc_curve(y_surge, oof_prob)
        roc_idx = np.linspace(0, len(fpr) - 1, min(28, len(fpr)), dtype=int)
        roc_points = [
            {"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4), "diagonal": round(float(fpr[i]), 4)}
            for i in roc_idx
        ]

        # Calibration bins (8 quantile bins of predicted probability)
        cal_points: List[Dict[str, Any]] = []
        quant_edges = np.unique(np.quantile(oof_prob, np.linspace(0.0, 1.0, 9)))
        if len(quant_edges) >= 3:
            bin_ids = np.digitize(oof_prob, quant_edges[1:-1], right=True)
            for b in range(len(quant_edges) - 1):
                mask = bin_ids == b
                if int(np.sum(mask)) >= 3:
                    cal_points.append(
                        {
                            "bin": f"D{b + 1}",
                            "predicted_pct": round(float(np.mean(oof_prob[mask])) * 100.0, 1),
                            "observed_pct": round(float(np.mean(y_surge[mask])) * 100.0, 1),
                            "count": int(np.sum(mask)),
                        }
                    )

        # Convert standardized coefficients (`betas[0]` = intercept, `betas[1:]` = slopes) into raw-unit calculator equation
        # logit(p) = beta_0 + sum_j beta_j * (x_j - mean_j) / sd_j
        #          = (beta_0 - sum_j beta_j * mean_j / sd_j) + sum_j (beta_j / sd_j) * x_j
        slope_std = betas[1:]
        se_std = ses[1:]
        raw_slopes = slope_std / sds
        raw_intercept = float(betas[0] - np.sum(slope_std * (means / sds)))

        q_vals = _bh_fdr(p_vals[1:])
        factors_table: List[Dict[str, Any]] = []
        for j, sp in enumerate(active_specs):
            b_j = float(slope_std[j])
            se_j = float(se_std[j])
            or_val = float(np.exp(np.clip(b_j, -4.0, 4.0)))
            or_lo = float(np.exp(np.clip(b_j - 1.96 * se_j, -5.0, 5.0)))
            or_hi = float(np.exp(np.clip(b_j + 1.96 * se_j, -5.0, 5.0)))
            p_j = float(p_vals[j + 1])
            q_j = float(q_vals[j])
            z_j = float(z_stats[j + 1])
            col_raw = X_raw[:, j]

            if abs(b_j) < 1e-5:
                direction = "neutral (L1 pruned)"
            elif b_j > 0:
                direction = "referral-amplifying"
            else:
                direction = "protective / dampening"

            scale_note = (
                "Active (1) vs Inactive (0)"
                if sp.is_binary
                else f"Per +1 SD (+{sds[j]:.2f} {sp.unit})"
            )

            factors_table.append(
                {
                    "key": sp.key,
                    "label": sp.label,
                    "short_label": sp.short_label,
                    "domain": sp.domain,
                    "unit": sp.unit,
                    "is_binary": sp.is_binary,
                    "scale_note": scale_note,
                    "description": sp.description,
                    "beta_std": round(b_j, 4),
                    "se_std": round(se_j, 4),
                    "raw_slope": round(float(raw_slopes[j]), 6),
                    "effect_ratio": round(or_val, 3),
                    "ci_lower_95": round(or_lo, 3),
                    "ci_upper_95": round(or_hi, 3),
                    "z_stat": round(z_j, 2),
                    "p_value": round(p_j, 5),
                    "q_value": round(q_j, 5),
                    "significance": _sig_stars(p_j),
                    "is_significant": bool(p_j < 0.05 and abs(b_j) >= 1e-4),
                    "ame_pp": round(float(ame_pp[j]), 2),
                    "vif": vifs[j],
                    "direction": direction,
                    "sample_mean": round(float(np.mean(col_raw)), 2),
                    "sample_sd": round(float(np.std(col_raw, ddof=1)), 2),
                    "sample_min": round(float(np.min(col_raw)), 2),
                    "sample_max": round(float(np.max(col_raw)), 2),
                    "sample_median": round(float(np.median(col_raw)), 2),
                }
            )

        # Sort factors by absolute z-statistic descending for clear ranking
        factors_sorted = sorted(factors_table, key=lambda r: abs(r["z_stat"]), reverse=True)

        # Build Marginal Response Curves & Quintile/Regime Distributions for EVERY active factor
        factor_profiles = self._build_factor_profiles(
            active_specs=active_specs,
            X_raw=X_raw,
            X_design=X_design,
            means=means,
            sds=sds,
            betas=betas,
            cov_matrix=cov_matrix,
            y_surge=y_surge,
            rate_1k=rate_1k,
            y_count=y_count,
            enrol=enrol,
            m_type=m_type,
        )

        # Pairwise Pearson correlation matrix + top collinear pairs
        corr_mat = np.corrcoef(X_raw, rowvar=False)
        corr_mat = np.nan_to_num(corr_mat, nan=0.0)
        short_labels = [sp.short_label for sp in active_specs]
        top_pairs: List[Dict[str, Any]] = []
        for i in range(len(active_specs)):
            for k in range(i + 1, len(active_specs)):
                r_ik = float(corr_mat[i, k])
                top_pairs.append(
                    {
                        "factor_a": active_specs[i].short_label,
                        "factor_b": active_specs[k].short_label,
                        "pearson_r": round(r_ik, 3),
                        "abs_r": round(abs(r_ik), 3),
                    }
                )
        top_pairs.sort(key=lambda d: d["abs_r"], reverse=True)

        # Representative anonymised cohort-period records for the Data Inspector table
        df_inspect = df.copy()
        df_inspect["surge_flag"] = y_surge
        df_inspect["predicted_prob_pct"] = np.round(in_sample_prob * 100.0, 1)
        # Take top 30 highest predicted surge probability rows + 30 recent chronological rows (deduplicated)
        top_idx = df_inspect.sort_values("predicted_prob_pct", ascending=False).head(30).index
        recent_idx = df_inspect.tail(35).index
        sel_idx = df_inspect.index.isin(top_idx.union(recent_idx))
        sub_inspect = df_inspect.loc[sel_idx].tail(60)

        sample_records: List[Dict[str, Any]] = []
        for _, row in sub_inspect.iterrows():
            rec: Dict[str, Any] = {
                "period": str(row["period_label"]),
                "academic_year": str(row.get("academic_year", "")),
                "cohort": str(row["cohort_label"]),
                "enrolments": int(row["enrolments"]),
                "referrals": int(row["referrals"]),
                "rate_per_1000": round(float(row["rate_per_1000"]), 2),
                "surge_flag": int(row["surge_flag"]),
                "predicted_prob_pct": float(row["predicted_prob_pct"]),
            }
            for sp in active_specs[:6]:
                rec[sp.key] = round(float(row[sp.key]), 2)
            sample_records.append(rec)

        model_meta = next((m for m in MODEL_CATALOG if m["id"] == m_type), MODEL_CATALOG[0])
        mean_cnt = float(np.mean(y_count))
        var_cnt = float(np.var(y_count, ddof=1)) if len(y_count) > 1 else 0.0

        sig_pos = [f for f in factors_sorted if f["beta_std"] > 0 and f["is_significant"]]
        sig_neg = [f for f in factors_sorted if f["beta_std"] < 0 and f["is_significant"]]

        return {
            "dataset_grain": grain,
            "is_synthetic": is_synth,
            "governance_banner": banner,
            "cohort_filter": cohort_filter,
            "available_cohorts": cohorts_avail,
            "use_lagged_behavioural": use_lagged_behavioural,
            "surge_quantile": q_int,
            "surge_threshold_rate_per_1000": round(thresh_rate, 2),
            "model": model_meta,
            "models_catalog": MODEL_CATALOG,
            "summary": {
                "n_observations": n_obs,
                "n_surge_events": int(np.sum(y_surge)),
                "surge_event_rate_pct": round(float(np.mean(y_surge)) * 100.0, 1),
                "mean_referrals": round(mean_cnt, 2),
                "mean_rate_per_1000": round(float(np.mean(rate_1k)), 2),
                "dispersion_var_to_mean": round(var_cnt / max(1e-6, mean_cnt), 2),
                "nb_alpha": round(dispersion_alpha, 4),
                "cv_roc_auc": round(roc_auc, 3),
                "cv_pr_auc": round(pr_auc, 3),
                "brier_score": round(brier, 4),
                "classification_accuracy_pct": round(acc_pct, 1),
                "pseudo_r2": round(pseudo_r2, 3),
                "llr_pvalue": round(llr_pvalue, 6),
                "aic": round(aic_val, 1),
                "max_vif": round(max(vifs) if vifs else 1.0, 2),
                "top_amplifying_factor": sig_pos[0] if sig_pos else (factors_sorted[0] if factors_sorted else None),
                "top_protective_factor": sig_neg[0] if sig_neg else None,
            },
            "calculator_equation": {
                "raw_intercept": round(raw_intercept, 6),
                "baseline_prob_pct": round(float(np.mean(in_sample_prob)) * 100.0, 2),
                "mean_enrolments": round(float(np.mean(enrol)), 1),
                "is_count_rate_model": m_type == "negbin_irr",
            },
            "factors": factors_sorted,
            "factor_profiles": factor_profiles,
            "diagnostics": {
                "roc_curve": roc_points,
                "calibration_curve": cal_points,
                "correlation_labels": short_labels,
                "correlation_matrix": [[round(float(v), 3) for v in row] for row in corr_mat],
                "top_correlated_pairs": top_pairs[:8],
            },
            "sample_records": sample_records,
            "methodology_notes": [
                "Governance & Ecological Inference Boundary: Models operate strictly on anonymised cohort-period aggregates and never score or profile individual students.",
                f"Standardization Convention: Continuous covariates are standardized to 1 SD so {model_meta['effect_label']} values compare relative effect magnitudes on a common scale, while binary calendar/cohort indicators compare Active (1) vs Inactive (0).",
                "Out-of-Sample Discrimination: ROC-AUC, PR-AUC, Brier calibration, and decile reliability curves are computed via 5-fold stratified cross-validation.",
                "Multiple-Testing Protection: Alongside two-sided Wald p-values, Benjamini-Hochberg False Discovery Rate (FDR) q-values guard against spurious factor discovery.",
            ],
        }

    def _fit_inferential_model(
        self,
        m_type: str,
        X_with_const: np.ndarray,
        X_design: np.ndarray,
        y_surge: np.ndarray,
        y_count: np.ndarray,
        enrol: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float, np.ndarray, float]:
        p_dim = X_with_const.shape[1]
        mean_y = max(0.5, float(np.mean(y_count)))
        var_y = float(np.var(y_count, ddof=1)) if len(y_count) > 1 else mean_y
        alpha_est = float(np.clip((var_y - mean_y) / max(1.0, mean_y ** 2), 0.03, 0.85))

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            if m_type == "logistic_mle":
                try:
                    logit_mod = sm.Logit(y_surge, X_with_const)
                    res = logit_mod.fit(disp=False, maxiter=200, method="bfgs")
                    cov = np.asarray(res.cov_params(), dtype=float)
                    if not np.all(np.isfinite(cov)) or np.max(np.diag(cov)) > 25.0:
                        raise ValueError("Near-separation detected; switching to mild L2-stabilized Logit.")
                    betas = np.asarray(res.params, dtype=float)
                    ses = np.sqrt(np.maximum(1e-8, np.diag(cov)))
                    z_stats = betas / ses
                    p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_stats)))
                    pseudo_r2 = float(np.clip(res.prsquared, 0.0, 0.99))
                    llr_p = float(res.llr_pvalue) if np.isfinite(res.llr_pvalue) else 0.0
                    aic_v = float(res.aic)
                    probs = np.asarray(res.predict(X_with_const), dtype=float)
                except Exception:
                    clf = LogisticRegression(C=2.0, penalty="l2", solver="lbfgs", max_iter=500)
                    clf.fit(X_design, y_surge)
                    betas = np.concatenate([[float(clf.intercept_[0])], clf.coef_[0].astype(float)])
                    probs = clf.predict_proba(X_design)[:, 1]
                    w = np.maximum(1e-4, probs * (1.0 - probs))
                    hess = X_with_const.T @ (X_with_const * w[:, None]) + 0.5 * np.eye(p_dim)
                    cov = np.linalg.pinv(hess)
                    ses = np.sqrt(np.maximum(1e-8, np.diag(cov)))
                    z_stats = betas / ses
                    p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_stats)))
                    ll_mod = float(np.sum(y_surge * np.log(np.clip(probs, 1e-6, 1 - 1e-6)) + (1 - y_surge) * np.log(np.clip(1 - probs, 1e-6, 1 - 1e-6))))
                    p_bar = float(np.clip(np.mean(y_surge), 1e-4, 1 - 1e-4))
                    ll_null = float(len(y_surge) * (p_bar * np.log(p_bar) + (1 - p_bar) * np.log(1 - p_bar)))
                    pseudo_r2 = float(np.clip(1.0 - ll_mod / min(-1e-6, ll_null), 0.0, 0.99))
                    llr_p = float(1.0 - stats.chi2.cdf(max(0.0, 2.0 * (ll_mod - ll_null)), df=max(1, p_dim - 1)))
                    aic_v = float(2 * p_dim - 2 * ll_mod)

                dp_dx = float(np.mean(probs * (1.0 - probs)))
                ame_pp = betas[1:] * dp_dx * 100.0
                return betas, ses, z_stats, p_vals, ame_pp, cov, pseudo_r2, llr_p, aic_v, probs, alpha_est

            if m_type == "binomial_logit":
                successes = np.minimum(enrol - 1.0, np.maximum(0.0, y_count))
                failures = np.maximum(1.0, enrol - successes)
                endog_bin = np.column_stack([successes, failures])
                glm_bin = sm.GLM(endog_bin, X_with_const, family=sm.families.Binomial())
                res = glm_bin.fit(cov_type="HC3", maxiter=200)
                betas = np.asarray(res.params, dtype=float)
                cov = np.asarray(res.cov_params(), dtype=float)
                ses = np.sqrt(np.maximum(1e-8, np.diag(cov)))
                z_stats = betas / ses
                p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_stats)))
                pseudo_r2 = float(np.clip(1.0 - (res.deviance / max(1e-6, res.null_deviance)), 0.0, 0.99))
                lr_stat = max(0.0, float(res.null_deviance - res.deviance))
                llr_p = float(1.0 - stats.chi2.cdf(lr_stat, df=max(1, p_dim - 1)))
                aic_v = float(res.aic)
                per_student_p = np.asarray(res.predict(X_with_const), dtype=float)
                # Calibrate a smooth monotone surge probability from predicted linear rate score for inspector
                lin_score = X_with_const @ betas
                z_sc = (lin_score - np.mean(lin_score)) / max(1e-6, float(np.std(lin_score)))
                probs = 1.0 / (1.0 + np.exp(-(np.log(max(0.05, float(np.mean(y_surge))) / max(0.05, 1.0 - float(np.mean(y_surge)))) + 1.6 * z_sc)))
                # AME expressed in referrals per 1,000 students for grouped binomial
                ame_pp = betas[1:] * float(np.mean(per_student_p * (1.0 - per_student_p))) * 1000.0
                return betas, ses, z_stats, p_vals, ame_pp, cov, pseudo_r2, llr_p, aic_v, probs, alpha_est

            if m_type == "lasso_l1":
                cv_l1 = LogisticRegressionCV(
                    Cs=10,
                    cv=5,
                    penalty="l1",
                    solver="liblinear",
                    scoring="roc_auc",
                    random_state=42,
                    max_iter=500,
                )
                cv_l1.fit(X_design, y_surge)
                betas = np.concatenate([[float(cv_l1.intercept_[0])], cv_l1.coef_[0].astype(float)])
                probs = cv_l1.predict_proba(X_design)[:, 1]

                # Fast bootstrap (60 resamples) at selected C for empirical SEs & covariance
                c_best = float(cv_l1.C_[0])
                rng_b = np.random.default_rng(42)
                boot_coefs = []
                n_samples = len(y_surge)
                for _ in range(60):
                    idx_b = rng_b.integers(0, n_samples, size=n_samples)
                    if len(np.unique(y_surge[idx_b])) < 2:
                        continue
                    m_b = LogisticRegression(
                        C=c_best, penalty="l1", solver="liblinear", random_state=42, max_iter=300
                    )
                    m_b.fit(X_design[idx_b], y_surge[idx_b])
                    boot_coefs.append(np.concatenate([[float(m_b.intercept_[0])], m_b.coef_[0]]))
                boot_arr = np.asarray(boot_coefs, dtype=float)
                cov = np.cov(boot_arr, rowvar=False) if len(boot_arr) > 4 else 0.04 * np.eye(p_dim)
                ses = np.sqrt(np.maximum(1e-6, np.diag(cov)))
                z_stats = np.where(np.abs(betas) < 1e-5, 0.0, betas / ses)
                p_vals = np.where(np.abs(betas) < 1e-5, 1.0, 2.0 * (1.0 - stats.norm.cdf(np.abs(z_stats))))

                ll_mod = float(np.sum(y_surge * np.log(np.clip(probs, 1e-6, 1 - 1e-6)) + (1 - y_surge) * np.log(np.clip(1 - probs, 1e-6, 1 - 1e-6))))
                p_bar = float(np.clip(np.mean(y_surge), 1e-4, 1 - 1e-4))
                ll_null = float(len(y_surge) * (p_bar * np.log(p_bar) + (1 - p_bar) * np.log(1 - p_bar)))
                pseudo_r2 = float(np.clip(1.0 - ll_mod / min(-1e-6, ll_null), 0.0, 0.99))
                k_active = int(np.sum(np.abs(betas[1:]) >= 1e-5)) + 1
                llr_p = float(1.0 - stats.chi2.cdf(max(0.0, 2.0 * (ll_mod - ll_null)), df=max(1, k_active)))
                aic_v = float(2 * k_active - 2 * ll_mod)
                dp_dx = float(np.mean(probs * (1.0 - probs)))
                ame_pp = betas[1:] * dp_dx * 100.0
                return betas, ses, z_stats, p_vals, ame_pp, cov, pseudo_r2, llr_p, aic_v, probs, alpha_est

            # `negbin_irr`: Overdispersed Negative Binomial Count GLM with log(enrolment) offset
            glm_nb = sm.GLM(
                y_count,
                X_with_const,
                family=sm.families.NegativeBinomial(alpha=alpha_est),
                offset=np.log(enrol),
            )
            res = glm_nb.fit(maxiter=200)
            betas = np.asarray(res.params, dtype=float)
            cov = np.asarray(res.cov_params(), dtype=float)
            ses = np.sqrt(np.maximum(1e-8, np.diag(cov)))
            z_stats = betas / ses
            p_vals = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_stats)))
            pseudo_r2 = float(np.clip(1.0 - (res.deviance / max(1e-6, res.null_deviance)), 0.0, 0.99))
            lr_stat = max(0.0, float(res.null_deviance - res.deviance))
            llr_p = float(1.0 - stats.chi2.cdf(lr_stat, df=max(1, p_dim - 1)))
            aic_v = float(res.aic)
            mu_pred = np.asarray(res.predict(X_with_const, offset=np.log(enrol)), dtype=float)
            rate_pred = (mu_pred / enrol) * 1000.0
            z_sc = (rate_pred - np.mean(rate_pred)) / max(1e-6, float(np.std(rate_pred)))
            probs = 1.0 / (1.0 + np.exp(-(np.log(max(0.05, float(np.mean(y_surge))) / max(0.05, 1.0 - float(np.mean(y_surge)))) + 1.65 * z_sc)))
            # Marginal effect in referrals per 1,000 students
            ame_pp = betas[1:] * float(np.mean((mu_pred / enrol) * 1000.0))
            return betas, ses, z_stats, p_vals, ame_pp, cov, pseudo_r2, llr_p, aic_v, probs, alpha_est

    def _compute_cv_probabilities(
        self,
        X_design: np.ndarray,
        y_surge: np.ndarray,
        m_type: str,
    ) -> np.ndarray:
        oof = np.zeros(len(y_surge), dtype=float)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        pen = "l1" if m_type == "lasso_l1" else "l2"
        solver = "liblinear" if pen == "l1" else "lbfgs"

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for tr_idx, va_idx in skf.split(X_design, y_surge):
                clf = LogisticRegression(C=1.2, penalty=pen, solver=solver, max_iter=400, random_state=42)
                clf.fit(X_design[tr_idx], y_surge[tr_idx])
                oof[va_idx] = clf.predict_proba(X_design[va_idx])[:, 1]
        return oof

    def _build_factor_profiles(
        self,
        active_specs: List[FactorSpec],
        X_raw: np.ndarray,
        X_design: np.ndarray,
        means: np.ndarray,
        sds: np.ndarray,
        betas: np.ndarray,
        cov_matrix: np.ndarray,
        y_surge: np.ndarray,
        rate_1k: np.ndarray,
        y_count: np.ndarray,
        enrol: np.ndarray,
        m_type: str,
    ) -> Dict[str, Any]:
        profiles: Dict[str, Any] = {}
        x_bar_design = np.mean(X_design, axis=0)

        for j, sp in enumerate(active_specs):
            col_raw = X_raw[:, j]
            if sp.is_binary:
                grid_raw = np.array([0.0, 1.0], dtype=float)
            else:
                lo_v = float(np.percentile(col_raw, 2))
                hi_v = float(np.percentile(col_raw, 98))
                if hi_v <= lo_v:
                    lo_v, hi_v = float(np.min(col_raw)), float(np.max(col_raw))
                grid_raw = np.linspace(lo_v, hi_v, 25)

            X_grid = np.tile(x_bar_design, (len(grid_raw), 1))
            X_grid[:, j] = grid_raw if sp.is_binary else (grid_raw - means[j]) / sds[j]
            X_grid_c = np.column_stack([np.ones(len(grid_raw)), X_grid])

            eta = X_grid_c @ betas
            var_eta = np.maximum(1e-8, np.sum((X_grid_c @ cov_matrix) * X_grid_c, axis=1))
            se_eta = np.sqrt(var_eta)

            if m_type == "negbin_irr":
                # Expected rate per 1,000 learners (offset = log(1000))
                scale_1k = 1000.0
                val_mid = scale_1k * np.exp(np.clip(eta, -8.0, 4.0))
                val_lo = scale_1k * np.exp(np.clip(eta - 1.96 * se_eta, -8.0, 4.0))
                val_hi = scale_1k * np.exp(np.clip(eta + 1.96 * se_eta, -8.0, 4.0))
                y_axis_unit = "Expected Referrals / 1,000"
            elif m_type == "binomial_logit":
                # Per-1,000 learner referral probability * 1000
                p_mid = 1.0 / (1.0 + np.exp(-np.clip(eta, -10.0, 4.0)))
                p_lo = 1.0 / (1.0 + np.exp(-np.clip(eta - 1.96 * se_eta, -10.0, 4.0)))
                p_hi = 1.0 / (1.0 + np.exp(-np.clip(eta + 1.96 * se_eta, -10.0, 4.0)))
                val_mid, val_lo, val_hi = p_mid * 1000.0, p_lo * 1000.0, p_hi * 1000.0
                y_axis_unit = "Predicted Referrals / 1,000"
            else:
                p_mid = 1.0 / (1.0 + np.exp(-np.clip(eta, -8.0, 8.0)))
                p_lo = 1.0 / (1.0 + np.exp(-np.clip(eta - 1.96 * se_eta, -8.0, 8.0)))
                p_hi = 1.0 / (1.0 + np.exp(-np.clip(eta + 1.96 * se_eta, -8.0, 8.0)))
                val_mid, val_lo, val_hi = p_mid * 100.0, p_lo * 100.0, p_hi * 100.0
                y_axis_unit = "Predicted Surge Probability (%)"

            curve_pts = [
                {
                    "x": round(float(grid_raw[i]), 2),
                    "predicted": round(float(val_mid[i]), 2),
                    "ci_band": [round(float(val_lo[i]), 2), round(float(val_hi[i]), 2)],
                    "lower_95": round(float(val_lo[i]), 2),
                    "upper_95": round(float(val_hi[i]), 2),
                }
                for i in range(len(grid_raw))
            ]

            # Empirical bins (2 regimes for binary, up to 5 quintiles for continuous)
            bins_out: List[Dict[str, Any]] = []
            if sp.is_binary:
                for b_val, b_lbl in [(0, "Inactive (0)"), (1, "Active (1)")]:
                    mask = np.isclose(col_raw, b_val)
                    if int(np.sum(mask)) > 0:
                        bins_out.append(
                            {
                                "bin_label": b_lbl,
                                "n_obs": int(np.sum(mask)),
                                "mean_x": float(b_val),
                                "surge_rate_pct": round(float(np.mean(y_surge[mask])) * 100.0, 1),
                                "mean_rate_per_1000": round(float(np.mean(rate_1k[mask])), 2),
                                "mean_referrals": round(float(np.mean(y_count[mask])), 2),
                            }
                        )
            else:
                edges = np.unique(np.quantile(col_raw, [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]))
                if len(edges) >= 3:
                    b_ids = np.digitize(col_raw, edges[1:-1], right=True)
                    for b_i in range(len(edges) - 1):
                        mask = b_ids == b_i
                        if int(np.sum(mask)) > 0:
                            bins_out.append(
                                {
                                    "bin_label": f"Q{b_i + 1} ({edges[b_i]:.1f}–{edges[b_i + 1]:.1f})",
                                    "n_obs": int(np.sum(mask)),
                                    "mean_x": round(float(np.mean(col_raw[mask])), 2),
                                    "surge_rate_pct": round(float(np.mean(y_surge[mask])) * 100.0, 1),
                                    "mean_rate_per_1000": round(float(np.mean(rate_1k[mask])), 2),
                                    "mean_referrals": round(float(np.mean(y_count[mask])), 2),
                                }
                            )

            profiles[sp.key] = {
                "key": sp.key,
                "label": sp.label,
                "unit": sp.unit,
                "is_binary": sp.is_binary,
                "y_axis_unit": y_axis_unit,
                "response_curve": curve_pts,
                "empirical_bins": bins_out,
            }

        return profiles


data_explorer_service = DataExplorerService()
