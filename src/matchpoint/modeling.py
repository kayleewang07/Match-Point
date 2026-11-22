"""Train and select the challenger model. The holdout season is never touched here
except for the final predictions with frozen, validation-chosen settings."""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config, db
from .features import (ALL_FEATURES, CONTEXT_FEATURES, ELO_ONLY_FEATURES, EXPERIENCE_FEATURES,
                       FORM_FEATURES)

FEATURE_SETS = {
    "elo_only": ELO_ONLY_FEATURES,
    "elo_plus_experience": ELO_ONLY_FEATURES + EXPERIENCE_FEATURES,
    "elo_plus_experience_form": ELO_ONLY_FEATURES + EXPERIENCE_FEATURES + FORM_FEATURES,
    "full": ALL_FEATURES,
}
# Columns that must never be model inputs (current-match outcome information or identifiers)
FORBIDDEN = {"dog_won", "winner_side", "score_raw", "incomplete_score", "match_id", "dog_id", "fav_id",
             "dog_name", "fav_name", "tournament", "tournament_id", "match_date", "season", "split"}


def load_rows(url: str | None = None) -> pd.DataFrame:
    with db.connect(url) as conn:
        df = db.read_sql(conn, "SELECT * FROM model_rows")
    df["match_date"] = pd.to_datetime(df["match_date"])
    for c in ALL_FEATURES + ["dog_won"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df.sort_values(["match_date", "match_id"]).reset_index(drop=True)


def make_logreg(C: float):
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000))


def make_gbt(learning_rate, max_leaf_nodes, min_samples_leaf, l2_regularization, max_iter):
    return HistGradientBoostingClassifier(
        learning_rate=learning_rate, max_leaf_nodes=max_leaf_nodes, min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization, max_iter=max_iter, early_stopping=False,
        random_state=config.RANDOM_SEED)


LOGREG_GRID = [{"C": c} for c in [0.003, 0.01, 0.03, 0.1, 0.3, 1.0]]
GBT_GRID = [dict(zip(["learning_rate", "max_leaf_nodes", "min_samples_leaf", "l2_regularization", "max_iter"], v))
            for v in itertools.product([0.03, 0.08], [4, 8, 24], [100, 400, 1000], [0.0, 1.0], [80, 150, 400])]
FACTORIES = {"logreg": (make_logreg, LOGREG_GRID), "gbt": (make_gbt, GBT_GRID)}


def metrics(y, p) -> dict:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"log_loss": float(log_loss(y, p, labels=[0, 1])), "brier": float(brier_score_loss(y, p)), "n": int(len(y))}


def fit_predict(kind, params, features, train, test):
    for f in features:
        assert f not in FORBIDDEN, f"forbidden feature {f}"
    make, _ = FACTORIES[kind]
    model = make(**params).fit(train[features], train["dog_won"])
    return model, model.predict_proba(test[features])[:, 1]


def tune(rows: pd.DataFrame, features=ALL_FEATURES) -> dict:
    train = rows[rows["split"] == "train"]; valid = rows[rows["split"] == "valid"]
    out = {"elo": {"params": None, "valid": metrics(valid["dog_won"], valid["elo_prob_dog"])}}
    trials = []
    for kind, (_, grid) in FACTORIES.items():
        best = None
        for params in grid:
            _, p = fit_predict(kind, params, features, train, valid)
            m = metrics(valid["dog_won"], p)
            trials.append({"model": kind, **params, **m})
            if best is None or m["log_loss"] < best["valid"]["log_loss"]:
                best = {"params": params, "valid": m}
        out[kind] = best
    out["_trials"] = trials
    return out


def main(url: str | None = None) -> dict:
    rows = load_rows(url)
    tuned = tune(rows)
    challenger = min(["logreg", "gbt"], key=lambda k: tuned[k]["valid"]["log_loss"])
    print({k: v["valid"] for k, v in tuned.items() if not k.startswith("_")})
    print("challenger:", challenger, tuned[challenger]["params"])

    trainval = rows[rows["split"].isin(["train", "valid"])]
    train = rows[rows["split"] == "train"]
    holdout = rows[rows["split"] == "holdout"].copy()
    valid = rows[rows["split"] == "valid"].copy()

    # validation-season predictions (fit on train) for slate-level selection diagnostics
    preds_valid = valid[["match_id"]].copy()
    preds_valid["p_elo"] = valid["elo_prob_dog"]
    for kind in ("logreg", "gbt"):
        _, preds_valid[f"p_{kind}"] = fit_predict(kind, tuned[kind]["params"], ALL_FEATURES, train, valid)

    # final: refit chosen settings on train+valid, predict the untouched holdout season
    preds = holdout[["match_id"]].copy()
    preds["p_elo"] = holdout["elo_prob_dog"]
    final_models = {}
    for kind in ("logreg", "gbt"):
        final_models[kind], preds[f"p_{kind}"] = fit_predict(kind, tuned[kind]["params"], ALL_FEATURES, trainval, holdout)

    # ablation: challenger family + chosen hyperparameters, nested feature sets
    ablation = {}
    for name, feats in FEATURE_SETS.items():
        _, pv = fit_predict(challenger, tuned[challenger]["params"], feats, train, valid)
        _, ph = fit_predict(challenger, tuned[challenger]["params"], feats, trainval, holdout)
        preds_valid[f"p_abl_{name}"] = pv
        preds[f"p_abl_{name}"] = ph
        ablation[name] = {"features": feats, "valid": metrics(valid["dog_won"], pv)}

    importances = None
    if challenger == "logreg":
        lr = final_models["logreg"]
        names = lr[0].get_feature_names_out(ALL_FEATURES)
        importances = dict(sorted(zip(names, lr[-1].coef_[0].round(4).tolist()), key=lambda kv: -abs(kv[1])))

    config.RESULTS_DIR.mkdir(exist_ok=True)
    preds.to_csv(config.RESULTS_DIR / "holdout_predictions.csv", index=False)
    preds_valid.to_csv(config.RESULTS_DIR / "valid_predictions.csv", index=False)
    summary = {
        "challenger": challenger,
        "selection_rule": "lowest validation-season log loss among tuned logreg and gbt (fit on train seasons)",
        "tuned": {k: v for k, v in tuned.items() if not k.startswith("_")},
        "ablation": ablation,
        "logreg_standardized_coefficients": importances,
    }
    (config.RESULTS_DIR / "model_selection.json").write_text(json.dumps(summary, indent=2, default=str))
    pd.DataFrame(tuned["_trials"]).to_csv(config.RESULTS_DIR / "tuning_trials.csv", index=False)
    return summary


if __name__ == "__main__":
    main()
