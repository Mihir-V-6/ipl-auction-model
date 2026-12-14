"""Train sold/unsold models and validate on the 2026 auction.

Models: logistic regression (compact features) and LightGBM (all features,
default settings). Baselines: overall sold rate, and base price only.
Metrics: PR-AUC (headline), ROC-AUC, Brier score, calibration plot.

Also runs leave-one-auction-out over 2023-2026 to show how stable the
numbers are from one auction to the next.

Run from the repo root:
    python -m src.models.train
Outputs:
    reports/validation_2026.md, reports/figures/calibration_2026.png,
    reports/figures/shap_2026.png, data/processed/valid_preds_2026.csv
"""

from __future__ import annotations

import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.models.features import LOGIT_FEATURES, MANUAL, build_features, lgbm_features

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[2]
REPORTS = REPO / "reports"
FIG = REPORTS / "figures"
SEED = 42


def make_logit():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=0.5, max_iter=2000))


def make_lgbm():
    return lgb.LGBMClassifier(random_state=SEED, verbose=-1)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    y = train["sold"]
    feats = lgbm_features(train)
    out = {
        "sold rate": np.full(len(test), y.mean()),
        "base price only": LogisticRegression().fit(train[["log_base", "capped", "overseas"]], y)
                            .predict_proba(test[["log_base", "capped", "overseas"]])[:, 1],
        "logistic": make_logit().fit(train[LOGIT_FEATURES], y).predict_proba(test[LOGIT_FEATURES])[:, 1],
        "lightgbm": make_lgbm().fit(train[feats], y).predict_proba(test[feats])[:, 1],
    }
    out["blend"] = (out["logistic"] + out["lightgbm"]) / 2
    return out


def scores(y, p) -> dict[str, float]:
    return {"PR-AUC": average_precision_score(y, p), "ROC-AUC": roc_auc_score(y, p),
            "Brier": brier_score_loss(y, p)}


def main():
    auction = pd.read_csv(MANUAL / "auction_results.csv")
    df = build_features(auction)
    FIG.mkdir(parents=True, exist_ok=True)

    # --- 2026 hold-out
    train, test = df[df["auction_season"] < 2026], df[df["auction_season"] == 2026]
    preds = fit_predict(train, test)
    res = pd.DataFrame({k: scores(test["sold"], p) for k, p in preds.items()}).T.round(3)
    print(f"Hold-out 2026: n={len(test)}, sold rate {test['sold'].mean():.2f}\n{res.to_string()}")

    # by group
    grp = test["capped"].map({1: "capped", 0: "uncapped"}) + "_" + test["overseas"].map({1: "overseas", 0: "indian"})
    by = []
    for g in sorted(grp.unique()):
        m = (grp == g).values
        row = {"group": g, "n": m.sum(), "sold": int(test["sold"][m].sum())}
        if 0 < test["sold"][m].sum() < m.sum():
            for k in ["logistic", "lightgbm", "blend"]:
                row[f"{k} ROC-AUC"] = round(roc_auc_score(test["sold"][m], preds[k][m]), 3)
        by.append(row)
    by = pd.DataFrame(by)
    print(by.to_string(index=False))

    # --- leave-one-auction-out
    loo = []
    for s in sorted(df["auction_season"].unique()):
        tr, te = df[df["auction_season"] != s], df[df["auction_season"] == s]
        p = fit_predict(tr, te)
        for k, v in p.items():
            loo.append({"held_out": s, "model": k, **scores(te["sold"], v)})
    loo = pd.DataFrame(loo)
    loo_pr = loo.pivot(index="model", columns="held_out", values="PR-AUC").round(3)
    loo_pr["mean"] = loo_pr.mean(axis=1).round(3)
    loo_br = loo.pivot(index="model", columns="held_out", values="Brier").round(3)
    loo_br["mean"] = loo_br.mean(axis=1).round(3)
    print("\nLeave-one-auction-out PR-AUC\n", loo_pr.to_string())

    # --- calibration plot (2026)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--", label="perfect")
    for k, c in [("logistic", "#2a6fdb"), ("lightgbm", "#e07a1f"), ("blend", "#2c9a5c")]:
        fy, fx = calibration_curve(test["sold"], preds[k], n_bins=8, strategy="quantile")
        ax.plot(fx, fy, marker="o", color=c, label=k)
    ax.set(xlabel="Predicted P(sold)", ylabel="Observed sold rate", title="Calibration, 2026 auction",
           xlim=(0, 1), ylim=(0, 1))
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "calibration_2026.png", dpi=150)

    # --- SHAP on the 2026 LightGBM
    try:
        import shap
        feats = lgbm_features(train)
        m = make_lgbm().fit(train[feats], train["sold"])
        sv = shap.TreeExplainer(m).shap_values(test[feats])
        sv = sv[1] if isinstance(sv, list) else sv
        imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
        print("\nTop SHAP features (2026):\n", imp.head(12).round(3).to_string())
        plt.figure()
        shap.summary_plot(sv, test[feats], max_display=15, show=False)
        plt.tight_layout()
        plt.savefig(FIG / "shap_2026.png", dpi=150)
    except ImportError:
        imp = pd.Series(dtype=float)

    out = test[["auction_season", "name", "country", "capped", "overseas", "base_lakh", "sold"]].copy()
    for k in ["logistic", "lightgbm", "blend"]:
        out[f"p_{k}"] = preds[k].round(3)
    out.sort_values("p_blend", ascending=False).to_csv(REPO / "data" / "processed" / "valid_preds_2026.csv", index=False)

    md = [
        "# Validation on the 2026 auction",
        "",
        f"Trained on the 2023-2025 auctions ({len(train)} players), tested on 2026 ({len(test)} players, "
        f"{test['sold'].mean():.0%} sold).",
        "",
        "## Hold-out 2026",
        "",
        res.to_markdown(),
        "",
        "## By group (ROC-AUC within group)",
        "",
        by.to_markdown(index=False),
        "",
        "## Leave-one-auction-out, PR-AUC",
        "",
        loo_pr.to_markdown(),
        "",
        "## Leave-one-auction-out, Brier score (lower is better)",
        "",
        loo_br.to_markdown(),
        "",
        "## Top LightGBM features by mean |SHAP| (2026)",
        "",
        imp.head(12).round(3).to_frame("mean |SHAP|").to_markdown(),
        "",
        "Figures: `figures/calibration_2026.png`, `figures/shap_2026.png`.",
    ]
    (REPORTS / "validation_2026.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nwrote {REPORTS / 'validation_2026.md'}")


if __name__ == "__main__":
    main()
