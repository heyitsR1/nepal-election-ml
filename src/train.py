"""Train everything end to end and log it to MLflow.

    python -m src.train        (or: python src/train.py)

Steps:
 1. load the cleaned 2079 data and split whole constituencies into train / test
 2. log the baselines (constant, Rule A, Rule B, party-only logistic regression)
 3. log the leakage demo (vote count, vote share and rank included) so the trap is on record
 4. tune three model families with grouped 5-fold CV on the training seats
 5. pick the best family by CV PR-AUC, choose the threshold on out-of-fold predictions
 6. touch the test seats once, run slice analysis and permutation importance
 7. save models/model.joblib + model.json, check the round trip, register the model
 8. drift check: PSI between the training seats and the held-out test seats, plus one simulated shift
"""
import json
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `python src/train.py` also works

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import sklearn
from mlflow.tracking import MlflowClient
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, average_precision_score
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict

from src import config, data, evaluate, features

warnings.filterwarnings("ignore", category=UserWarning)


# ---------- small helpers ----------


def git_commit():
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=config.ROOT, text=True).strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=config.ROOT, text=True).strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def lineage_tags():
    return {
        "data_md5_2079": data.file_md5(config.RAW_2079),
        "git_commit": git_commit(),
        "split": f"GroupShuffleSplit by seat, test_share={config.TEST_SHARE}, seed={config.SEED}",
        "cv": f"GroupKFold({config.CV_FOLDS}) by seat",
    }


def fold_metrics(train_df, oof_scores, folds):
    """PR-AUC and top-1 seat accuracy on each validation fold, so we can report the spread."""
    pr, top1 = [], []
    for _, val_idx in folds:
        part = train_df.iloc[val_idx]
        pr.append(average_precision_score(part[config.TARGET], oof_scores[val_idx]))
        top1.append(evaluate.top1_seat_accuracy(part, oof_scores[val_idx]))
    return np.array(pr), np.array(top1)


def log_cv(pr, top1):
    mlflow.log_metrics({
        "cv_pr_auc_mean": pr.mean(), "cv_pr_auc_std": pr.std(),
        "cv_top1_seat_acc_mean": top1.mean(), "cv_top1_seat_acc_std": top1.std(),
    })
    for i, value in enumerate(pr):
        mlflow.log_metric("cv_pr_auc_fold", value, step=i)


def log_test(metrics, prefix="test_"):
    mlflow.log_metrics({prefix + k: v for k, v in metrics.items()})


def save_fig(fig, name):
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    mlflow.log_artifact(str(path))
    return path


# ---------- the model families and their grids ----------

MODEL_GRIDS = {
    "logistic_regression": (
        LogisticRegression(max_iter=3000),
        {"model__C": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]},
    ),
    "hist_gradient_boosting": (
        HistGradientBoostingClassifier(random_state=config.SEED),
        {
            "model__learning_rate": [0.03, 0.1],
            "model__max_depth": [2, 3, 5],
            "model__max_iter": [100, 300],
            "model__l2_regularization": [0.0, 1.0],
        },
    ),
    "random_forest": (
        RandomForestClassifier(n_estimators=300, random_state=config.SEED, n_jobs=-1),
        {
            "model__max_depth": [None, 8],
            "model__min_samples_leaf": [3, 10, 25],
            "model__max_features": ["sqrt", 0.5],
        },
    ),
}


def main():
    mlflow.set_tracking_uri(config.MLFLOW_URI)
    if mlflow.get_experiment_by_name(config.EXPERIMENT_NAME) is None:
        mlflow.create_experiment(config.EXPERIMENT_NAME, artifact_location=(config.ROOT / "mlruns").as_uri())
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    tags = lineage_tags()
    print("lineage:", tags)

    # 1. data and split
    df = data.load_clean()
    train_df, test_df = data.split_by_seat(df)
    X_train, y_train, g_train = train_df[config.RAW_INPUT_FEATURES], train_df[config.TARGET], train_df[config.GROUP_COL]
    X_test, y_test = test_df[config.RAW_INPUT_FEATURES], test_df[config.TARGET]
    cv = GroupKFold(n_splits=config.CV_FOLDS)
    folds = list(cv.split(X_train, y_train, groups=g_train))
    print(f"train: {len(train_df)} rows / {g_train.nunique()} seats, test: {len(test_df)} rows / {test_df[config.GROUP_COL].nunique()} seats")

    results = []  # one row per run for the comparison table

    # 2. baselines. The rules have nothing to fit, so they get the same folds and the same test seats.
    rules = {
        "baseline_constant_nobody_wins": evaluate.score_constant,
        "baseline_rule_A_big3_win": evaluate.score_rule_a,
        "baseline_rule_B_one_pick_per_seat": evaluate.score_rule_b,
    }
    for name, rule in rules.items():
        with mlflow.start_run(run_name=name):
            mlflow.set_tags({**tags, "kind": "baseline"})
            mlflow.log_params({"model": name, "threshold": 0.5})
            pr, top1 = fold_metrics(train_df, rule(train_df), folds)
            log_cv(pr, top1)
            test_metrics = evaluate.all_metrics(test_df, rule(test_df), 0.5)
            log_test(test_metrics)
            results.append({"run": name, "cv_pr_auc_mean": pr.mean(), "cv_pr_auc_std": pr.std(),
                            "cv_top1_mean": top1.mean(), **{"test_" + k: v for k, v in test_metrics.items()}})

    with mlflow.start_run(run_name="baseline_logreg_party_only"):
        mlflow.set_tags({**tags, "kind": "baseline"})
        party_model = features.make_party_only_pipeline(LogisticRegression(max_iter=1000))
        mlflow.log_params({"model": "LogisticRegression", "features": "party_group only", "C": 1.0})
        oof = cross_val_predict(party_model, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
        pr, top1 = fold_metrics(train_df, oof, folds)
        log_cv(pr, top1)
        threshold = evaluate.pick_threshold(train_df, oof)
        party_model.fit(X_train, y_train)
        test_metrics = evaluate.all_metrics(test_df, party_model.predict_proba(X_test)[:, 1], threshold)
        mlflow.log_param("threshold", round(threshold, 4))
        log_test(test_metrics)
        results.append({"run": "baseline_logreg_party_only", "cv_pr_auc_mean": pr.mean(), "cv_pr_auc_std": pr.std(),
                        "cv_top1_mean": top1.mean(), **{"test_" + k: v for k, v in test_metrics.items()}})

    # 3. leakage demo: what happens if post-count columns sneak in. Only CV, never shipped.
    with mlflow.start_run(run_name="LEAKAGE_DEMO_votes_and_rank_do_not_use"):
        mlflow.set_tags({**tags, "kind": "leakage_demo", "do_not_use": "true"})
        leaky_cols = config.RAW_INPUT_FEATURES + config.LEAKY_COLS
        leaky = features.make_pipeline(HistGradientBoostingClassifier(random_state=config.SEED),
                                       numeric_features=config.NUMERIC_FEATURES + config.LEAKY_COLS)
        oof = cross_val_predict(leaky, train_df[leaky_cols], y_train, cv=folds, method="predict_proba")[:, 1]
        pr, top1 = fold_metrics(train_df, oof, folds)
        mlflow.log_params({"model": "HistGradientBoosting", "features": "all + votes_received + vote_share + rank"})
        log_cv(pr, top1)
        print(f"leakage demo: CV PR-AUC {pr.mean():.3f} (this is why those columns are dropped)")

    # 4. tune each family inside grouped CV on the training seats only
    tuned = {}
    for family, (estimator, grid) in MODEL_GRIDS.items():
        with mlflow.start_run(run_name=f"tuned_{family}") as run:
            mlflow.set_tags({**tags, "kind": "candidate_model"})
            search = GridSearchCV(features.make_pipeline(estimator), grid, scoring="average_precision",
                                  cv=folds, n_jobs=-1, refit=True)
            search.fit(X_train, y_train)
            best = search.best_estimator_
            oof = cross_val_predict(best, X_train, y_train, cv=folds, method="predict_proba")[:, 1]
            pr, top1 = fold_metrics(train_df, oof, folds)
            threshold = evaluate.pick_threshold(train_df, oof)

            mlflow.log_params({"model": family, "features": ",".join(config.RAW_INPUT_FEATURES),
                               "seed": config.SEED, "threshold": round(threshold, 4), "grid_size": len(search.cv_results_["params"])})
            mlflow.log_params({k.replace("model__", ""): v for k, v in search.best_params_.items()})
            log_cv(pr, top1)
            grid_table = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
            grid_path = config.REPORTS_DIR / f"grid_{family}.csv"
            config.REPORTS_DIR.mkdir(exist_ok=True)
            grid_table.sort_values("rank_test_score").to_csv(grid_path, index=False)
            mlflow.log_artifact(str(grid_path))
            print(f"{family}: CV PR-AUC {pr.mean():.3f} ± {pr.std():.3f}, top-1 {top1.mean():.3f}, best {search.best_params_}")
            tuned[family] = {"model": best, "oof": oof, "threshold": threshold, "pr": pr, "top1": top1, "run_id": run.info.run_id}
            results.append({"run": f"tuned_{family}", "cv_pr_auc_mean": pr.mean(), "cv_pr_auc_std": pr.std(),
                            "cv_top1_mean": top1.mean()})

    # 5. choose the family by CV score only. The test seats have not been looked at yet.
    best_family = max(tuned, key=lambda f: tuned[f]["pr"].mean())
    chosen = tuned[best_family]
    final_model, threshold = chosen["model"], chosen["threshold"]
    print(f"chosen family: {best_family}, threshold {threshold:.3f}")

    # 6. the one look at the test seats
    with mlflow.start_run(run_name=f"FINAL_{best_family}") as final_run:
        mlflow.set_tags({**tags, "kind": "final", "stage": "final", "chosen_from_run": chosen["run_id"]})
        mlflow.log_params({"model": best_family, "threshold": round(threshold, 4), "seed": config.SEED,
                           "features": ",".join(config.RAW_INPUT_FEATURES),
                           "capacity_seats": config.CAMPAIGN_CAPACITY_SEATS,
                           "swing_band": f"{config.SWING_LOW}-{config.SWING_HIGH}",
                           "swing_seat_gap": config.SWING_GAP})
        mlflow.log_params({k: v for k, v in final_model.named_steps["model"].get_params().items()
                           if k in ("C", "learning_rate", "max_depth", "max_iter", "l2_regularization",
                                    "min_samples_leaf", "max_features", "n_estimators")})
        log_cv(chosen["pr"], chosen["top1"])

        test_scores = final_model.predict_proba(X_test)[:, 1]
        test_metrics = evaluate.all_metrics(test_df, test_scores, threshold)
        log_test(test_metrics)
        results.append({"run": f"FINAL_{best_family}", "cv_pr_auc_mean": chosen["pr"].mean(),
                        "cv_pr_auc_std": chosen["pr"].std(), "cv_top1_mean": chosen["top1"].mean(),
                        **{"test_" + k: v for k, v in test_metrics.items()}})
        print("test:", {k: round(v, 3) for k, v in test_metrics.items()})

        # Held-out predictions for all 165 seats: out-of-fold for training seats, final model for test seats.
        # Every prediction comes from a model that never saw that seat, so slices get more rows.
        heldout = pd.concat([train_df.assign(p_win=chosen["oof"], source="cv"),
                             test_df.assign(p_win=test_scores, source="test")], ignore_index=True)
        heldout.drop(columns=["candidate_name", "party_name", "edu_raw"]).to_csv(config.REPORTS_DIR / "heldout_predictions_2079.csv", index=False)

        slices = evaluate.slice_table(heldout, heldout["p_win"].values, threshold)
        slices.to_csv(config.REPORTS_DIR / "slices_2079.csv", index=False)
        mlflow.log_artifact(str(config.REPORTS_DIR / "slices_2079.csv"))

        swing = evaluate.swing_summary(heldout, heldout["p_win"].values)
        swing.to_csv(config.REPORTS_DIR / "swing_seats_2079.csv", index=False)
        mlflow.log_artifact(str(config.REPORTS_DIR / "swing_seats_2079.csv"))
        swing_all = heldout[(heldout["p_win"] >= config.SWING_LOW) & (heldout["p_win"] <= config.SWING_HIGH)]
        mlflow.log_metrics({"heldout_swing_band_n": len(swing_all),
                            "heldout_swing_band_win_rate": float(swing_all[config.TARGET].mean())})

        seats = evaluate.seat_table(heldout, heldout["p_win"].values)
        seats.to_csv(config.REPORTS_DIR / "seat_table_2079.csv", index=False)
        mlflow.log_artifact(str(config.REPORTS_DIR / "seat_table_2079.csv"))
        close = seats[seats["swing"]]
        mlflow.log_metrics({
            "heldout_swing_seats_n": len(close),
            "heldout_swing_seats_favourite_won": float(close["favourite_won"].mean()),
            "heldout_swing_seats_top_two_won": float((close["favourite_won"] + close["runner_up_won"]).mean()),
            "heldout_other_seats_favourite_won": float(seats.loc[~seats["swing"], "favourite_won"].mean()),
        })
        print(f"swing seats (top two within {config.SWING_GAP:.2f}): {len(close)}")

        # figures
        fig, ax = plt.subplots(figsize=(6, 4.5))
        PrecisionRecallDisplay.from_predictions(y_test, test_scores, name=f"{best_family}", ax=ax)
        PrecisionRecallDisplay.from_predictions(y_test, evaluate.score_rule_a(test_df), name="Rule A", ax=ax)
        PrecisionRecallDisplay.from_predictions(y_test, evaluate.score_rule_b(test_df), name="Rule B", ax=ax)
        ax.set_title("Precision-recall on the 42 held-out 2079 seats")
        save_fig(fig, "pr_curve_test.png")

        fig, ax = plt.subplots(figsize=(4.5, 4))
        ConfusionMatrixDisplay.from_predictions(y_test, (test_scores >= threshold).astype(int),
                                                display_labels=["lost", "won"], ax=ax, colorbar=False)
        ax.set_title(f"Test seats at threshold {threshold:.2f}")
        save_fig(fig, "confusion_matrix_test.png")

        frac_won, mean_pred = calibration_curve(heldout[config.TARGET], heldout["p_win"], n_bins=8, strategy="quantile")
        fig, ax = plt.subplots(figsize=(4.5, 4))
        ax.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
        ax.plot(mean_pred, frac_won, "o-", label=best_family)
        ax.axvspan(config.SWING_LOW, config.SWING_HIGH, color="orange", alpha=0.15, label="swing band")
        ax.set_xlabel("predicted win probability")
        ax.set_ylabel("share that actually won")
        ax.legend()
        ax.set_title("Calibration, held-out 2079 predictions")
        save_fig(fig, "calibration_heldout.png")

        perm = permutation_importance(final_model, X_test, y_test, scoring="average_precision",
                                      n_repeats=10, random_state=config.SEED, n_jobs=-1)
        importance = pd.DataFrame({"feature": X_test.columns, "importance_mean": perm.importances_mean,
                                   "importance_std": perm.importances_std}).sort_values("importance_mean")
        importance.to_csv(config.REPORTS_DIR / "permutation_importance.csv", index=False)
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.barh(importance["feature"], importance["importance_mean"], xerr=importance["importance_std"])
        ax.set_xlabel("drop in test PR-AUC when the column is shuffled")
        ax.set_title("Permutation importance")
        save_fig(fig, "permutation_importance.png")

        # 7. save the artifact + metadata, check the round trip, register the model
        config.MODELS_DIR.mkdir(exist_ok=True)
        joblib.dump(final_model, config.MODEL_PATH)
        reloaded = joblib.load(config.MODEL_PATH)
        same = np.allclose(reloaded.predict_proba(X_test)[:, 1], test_scores)
        assert same, "round trip failed: reloaded model gives different predictions"
        mlflow.log_metric("round_trip_ok", int(same))

        metadata = {
            "model_name": config.REGISTERED_MODEL_NAME,
            "model_version": "1.0.0",
            "model_family": best_family,
            "description": "Probability that this candidate wins their FPTP seat in a Nepal House of Representatives election, "
                           "scored after nominations close and before voting.",
            "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "training_rows": int(len(train_df)),
            "training_seats": int(g_train.nunique()),
            "training_data": "ECN 2079 (2022) FPTP candidates, training constituencies only",
            "data_md5_2079": tags["data_md5_2079"],
            "git_commit": tags["git_commit"],
            "mlflow_run_id": final_run.info.run_id,
            "input_features": config.RAW_INPUT_FEATURES,
            "categorical_features": config.CATEGORICAL_FEATURES,
            "numeric_features": config.NUMERIC_FEATURES,
            "engineered_features": ["party_province (target-encoded party strength in province)", "edu_missing"],
            "threshold_likely_winner": round(threshold, 4),
            "swing_band": [config.SWING_LOW, config.SWING_HIGH],
            "swing_seat_gap": config.SWING_GAP,
            "heldout_swing_seats": int(len(close)),
            "capacity_seats": config.CAMPAIGN_CAPACITY_SEATS,
            "test_metrics": {k: round(v, 4) for k, v in test_metrics.items()},
            "allowed_values": {
                "party_group": list(config.PARTY_LABELS),
                "gender": list(config.GENDER_LABELS),
                "province": list(config.PROVINCES.values()),
                "district": list(config.DISTRICTS.values()),
                "edu_level": "1-7 or null (see EDU_LABELS)",
            },
            "library_versions": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__,
                                 "pandas": pd.__version__, "numpy": np.__version__, "mlflow": mlflow.__version__},
        }
        config.META_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
        mlflow.log_artifact(str(config.META_PATH))
        # cloudpickle instead of MLflow's default skops format: skops refuses our own
        # src.features function and the tree objects unless each type is whitelisted by hand.
        mlflow.sklearn.log_model(final_model, name="model", input_example=X_test.head(3),
                                 serialization_format="cloudpickle",
                                 registered_model_name=config.REGISTERED_MODEL_NAME)
        client = MlflowClient()
        latest = max(client.search_model_versions(f"name='{config.REGISTERED_MODEL_NAME}'"), key=lambda v: int(v.version))
        client.set_registered_model_alias(config.REGISTERED_MODEL_NAME, "champion", latest.version)
        final_run_id = final_run.info.run_id

    # 8. drift check. There is only one election, so the reference is the training seats and the
    # "new batch" is the held-out test seats. The same code would compare a future nomination list with training.
    drift_cols = ["party_group", "gender", "province", "age", "edu_level", "has_experience",
                  "n_candidates", "n_major_rivals"]
    reference = heldout[heldout["source"] == "cv"]
    current = heldout[heldout["source"] == "test"]
    with mlflow.start_run(run_name="drift_check_train_vs_test"):
        mlflow.set_tags({**tags, "kind": "monitoring", "model_run_id": final_run_id})
        psi = evaluate.psi_table(reference, current, drift_cols + ["p_win"])
        psi.to_csv(config.REPORTS_DIR / "psi_train_vs_test.csv", index=False)
        mlflow.log_artifact(str(config.REPORTS_DIR / "psi_train_vs_test.csv"))
        for _, row in psi.iterrows():
            mlflow.log_metric(f"psi_{row['feature']}", row["psi"])
        flag_rate_change = (current["p_win"] >= threshold).mean() / (reference["p_win"] >= threshold).mean() - 1
        mlflow.log_metric("flag_rate_change_test_vs_train", flag_rate_change)

        # Simulated shift: the 2079 alliance breaks up and Congress, UML and Maoist all stand in every seat.
        # This is the kind of change the PSI alarm is there to catch before the list is used.
        shifted = current.copy()
        is_major = shifted["party_group"].isin(config.MAJOR_PARTIES)
        shifted["n_major_rivals"] = np.where(is_major, 2, 3)
        psi_sim = evaluate.psi(reference["n_major_rivals"], shifted["n_major_rivals"])
        mlflow.log_metric("psi_n_major_rivals_simulated_alliance_breakup", psi_sim)
        print(psi.to_string(index=False))
        print(f"simulated alliance break-up: PSI n_major_rivals = {psi_sim:.2f}")

    pd.DataFrame(results).to_csv(config.REPORTS_DIR / "results_table.csv", index=False)
    (config.REPORTS_DIR / "final_run_id.txt").write_text(final_run_id + "\n")
    print("final run id:", final_run_id)


if __name__ == "__main__":
    main()
