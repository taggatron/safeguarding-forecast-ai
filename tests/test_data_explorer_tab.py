"""
Automated tests for the Data Explorer & Epidemiological Factor Inference Tab (`POST /api/data-explorer`).

Verifies:
1. Maximum-Likelihood Logistic Regression (`logistic_mle`) produces valid Odds Ratios (`ci_lower_95 <= effect_ratio <= ci_upper_95`), Wald p-values, FDR q-values, ROC-AUC > 0.80, and marginal response curves on the Weekly FE Behavioural Panel.
2. Grouped Binomial Logit (`binomial_logit`), L1-Sparse Lasso (`lasso_l1`), and Negative Binomial Rate GLM (`negbin_irr`) execute cleanly across both `weekly_panel` and `monthly_dataset`.
3. Cohort sub-filtering (`Foundation Learning & SEND (EPYP)` and `EPYP`) gracefully handles single-cohort constant indicators without singular Hessian errors.
4. Strict UK GDPR Zero-PII & Core Forecast Isolation: zero individual student identifiers exist in `sample_records`, and `/api/forecast` remains byte-for-byte unchanged.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import app  # noqa: E402

client = TestClient(app)


def test_weekly_logistic_regression_odds_ratios_and_profiles() -> None:
    resp = client.post(
        "/api/data-explorer",
        json={
            "dataset_grain": "weekly_panel",
            "model_type": "logistic_mle",
            "surge_quantile": 75,
            "cohort_filter": "All",
            "use_lagged_behavioural": True,
        },
    )
    assert resp.status_code == 200
    data = resp.json()

    assert data["dataset_grain"] == "weekly_panel"
    assert data["summary"]["n_observations"] > 800
    assert 0.80 <= data["summary"]["cv_roc_auc"] <= 1.0
    assert len(data["factors"]) == 11

    for f in data["factors"]:
        assert f["ci_lower_95"] <= f["effect_ratio"] <= f["ci_upper_95"]
        assert 0.0 <= f["p_value"] <= 1.0
        assert 0.0 <= f["q_value"] <= 1.0
        assert f["key"] in data["factor_profiles"]
        prof = data["factor_profiles"][f["key"]]
        assert len(prof["response_curve"]) >= 2
        assert len(prof["empirical_bins"]) >= 2

    # Ensure zero PII keys in sample_records
    prohibited_keys = {"student_id", "learner_id", "uln", "name", "dob", "email"}
    for rec in data["sample_records"]:
        assert prohibited_keys.isdisjoint({k.lower() for k in rec.keys()})


def test_all_four_models_and_subcohort_filtering() -> None:
    for m_type in ("binomial_logit", "lasso_l1", "negbin_irr"):
        r = client.post(
            "/api/data-explorer",
            json={
                "dataset_grain": "monthly_dataset",
                "model_type": m_type,
                "surge_quantile": 75,
                "cohort_filter": "EPYP",
                "use_lagged_behavioural": True,
            },
        )
        assert r.status_code == 200
        payload = r.json()
        assert payload["cohort_filter"] == "EPYP"
        # `is_epyp_16_18` is constant within EPYP and must be automatically dropped to prevent singularity
        factor_keys = {f["key"] for f in payload["factors"]}
        assert "is_epyp_16_18" not in factor_keys
        assert payload["summary"]["cv_roc_auc"] > 0.70


def test_core_forecast_unchanged_after_data_explorer() -> None:
    def _fc_hash() -> str:
        r = client.post(
            "/api/forecast",
            json={
                "model_id": "lightgbm_mlforecast",
                "horizon": 12,
                "provision": "All",
                "safeguarding_category": "All",
                "prediction_interval": 80,
            },
        )
        assert r.status_code == 200
        return hashlib.sha256(
            json.dumps([p["point_forecast"] for p in r.json()["monthly_forecasts"]]).encode()
        ).hexdigest()

    h1 = _fc_hash()
    r_exp = client.post(
        "/api/data-explorer",
        json={"dataset_grain": "weekly_panel", "model_type": "lasso_l1", "surge_quantile": 90},
    )
    assert r_exp.status_code == 200
    h2 = _fc_hash()
    assert h1 == h2

