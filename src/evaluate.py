import json
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore", category=UserWarning)
from sklearn.metrics import (
    accuracy_score, log_loss, roc_auc_score,
    confusion_matrix, classification_report, RocCurveDisplay,
)
from sklearn.calibration import CalibrationDisplay

FIGURES_DIR = os.path.join("reports", "figures")
THRESHOLD_PATH = os.path.join("models", "threshold.json")


def _load_threshold() -> float:
    if os.path.exists(THRESHOLD_PATH):
        with open(THRESHOLD_PATH) as f:
            return float(json.load(f).get("threshold", 0.5))
    return 0.5


def _save(fig, name: str):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")


def evaluate_model(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    from src.model import align_features_for_model
    X_test = align_features_for_model(model, X_test)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    ll = log_loss(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    opt_t = _load_threshold()
    y_pred_opt = (y_prob >= opt_t).astype(int)
    acc_opt = accuracy_score(y_test, y_pred_opt)

    print("\n=== Model Evaluation ===")
    print(f"Accuracy (T=0.50):  {acc:.4f}")
    print(f"Accuracy (T={opt_t:.2f}): {acc_opt:.4f}")
    print(f"Log Loss:           {ll:.4f}")
    print(f"ROC-AUC:            {auc:.4f}")
    print(f"\nClassification Report (T={opt_t:.2f}):")
    print(classification_report(y_test, y_pred_opt, target_names=["Away Win", "Home Win"]))

    return {"accuracy": acc, "accuracy_opt": acc_opt, "threshold": opt_t,
            "log_loss": ll, "roc_auc": auc}


def compare_and_select(individual, ensemble, X_test, y_test,
                       stacking=None, calibrated_ensemble=None, playoff_model=None):
    from src.model import align_features_for_model
    X_ind = align_features_for_model(individual, X_test)
    X_ens = align_features_for_model(ensemble, X_test)

    ind_auc = roc_auc_score(y_test, individual.predict_proba(X_ind)[:, 1])
    ens_auc = roc_auc_score(y_test, ensemble.predict_proba(X_ens)[:, 1])

    print("\n=== Model Comparison ===")
    print(f"  Best individual AUC: {ind_auc:.4f}")
    print(f"  Ensemble AUC:        {ens_auc:.4f}")

    best_model, best_name, best_auc = individual, "Individual", ind_auc
    if ens_auc > best_auc:
        best_model, best_name, best_auc = ensemble, "Ensemble", ens_auc

    if stacking is not None:
        X_stack = align_features_for_model(stacking, X_test)
        stack_auc = roc_auc_score(y_test, stacking.predict_proba(X_stack)[:, 1])
        print(f"  Stacking AUC:        {stack_auc:.4f}")
        if stack_auc > best_auc:
            best_model, best_name, best_auc = stacking, "Stacking", stack_auc

    if calibrated_ensemble is not None:
        try:
            X_cal = align_features_for_model(calibrated_ensemble, X_test)
            cal_auc = roc_auc_score(y_test, calibrated_ensemble.predict_proba(X_cal)[:, 1])
            print(f"  Calibrated Ensemble AUC: {cal_auc:.4f}")
            if cal_auc > best_auc:
                best_model, best_name, best_auc = calibrated_ensemble, "CalibratedEnsemble", cal_auc
        except Exception as e:
            print(f"  Calibrated ensemble comparison failed: {e}")

    print(f"  -> {best_name} selected (AUC {best_auc:.4f})")

    # Evaluate dedicated playoff model on playoff-only test games
    if playoff_model is not None and "IS_PLAYOFF" in X_test.columns:
        try:
            po_mask = X_test["IS_PLAYOFF"] == 1
            n_po = po_mask.sum()
            if n_po >= 50:
                X_po = X_test[po_mask]
                y_po = y_test[po_mask]
                X_po_aligned = align_features_for_model(playoff_model, X_po)
                po_auc = roc_auc_score(y_po, playoff_model.predict_proba(X_po_aligned)[:, 1])
                po_acc = accuracy_score(y_po, playoff_model.predict(X_po_aligned))
                # Compare regular model on same playoff subset
                X_reg_po = align_features_for_model(best_model, X_po)
                reg_po_auc = roc_auc_score(y_po, best_model.predict_proba(X_reg_po)[:, 1])
                reg_po_acc = accuracy_score(y_po, best_model.predict(X_reg_po))
                print(f"\n=== Playoff Model Evaluation ({n_po} playoff test games) ===")
                print(f"  Regular model  — AUC: {reg_po_auc:.4f}  Acc: {reg_po_acc:.4f}")
                print(f"  Playoff model  — AUC: {po_auc:.4f}  Acc: {po_acc:.4f}")
            else:
                print(f"\n  Playoff model: only {n_po} playoff games in test set, skipping eval.")
        except Exception as e:
            print(f"  Playoff model evaluation failed: {e}")

    return best_model, best_name


def plot_confusion_matrix(model, X_test, y_test):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Away Win", "Home Win"],
                yticklabels=["Away Win", "Home Win"], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    _save(fig, "confusion_matrix.png")


def plot_roc_curve(model, X_test, y_test):
    y_prob = model.predict_proba(X_test)[:, 1]
    fig, ax = plt.subplots(figsize=(7, 6))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax, name="Model")
    ax.plot([0, 1], [0, 1], "k--", label="Random chance")
    ax.set_title("ROC Curve")
    ax.legend(loc="lower right")
    _save(fig, "roc_curve.png")


def plot_calibration_curve(model, X_test, y_test):
    y_prob = model.predict_proba(X_test)[:, 1]
    fig, ax = plt.subplots(figsize=(7, 6))
    CalibrationDisplay.from_predictions(y_test, y_prob,
                                        n_bins=10, strategy="uniform",
                                        ax=ax, name="Model")
    ax.set_title("Calibration Curve")
    _save(fig, "calibration_curve.png")


def plot_feature_importance(model, feature_names: list):
    # EnsembleClassifier / StackingEnsemble have no single set of importances
    if hasattr(model, "estimators") or hasattr(model, "base_models"):
        print("  Skipping feature importance: not available for ensemble.")
        return

    best = model.best_estimator_ if hasattr(model, "best_estimator_") else model
    if not hasattr(best, "named_steps"):
        print("  Skipping feature importance: model has no named_steps.")
        return
    clf = best.named_steps["clf"]

    if hasattr(clf, "coef_"):
        importances = clf.coef_[0]
        title = "Feature Coefficients (Logistic Regression)\nBlue = favors Home Win, Red = favors Away Win"
    elif hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        title = "Feature Importances (Tree Model)"
    else:
        print("  Could not extract feature importances.")
        return

    coef_df = pd.DataFrame({"feature": feature_names, "coefficient": importances})
    coef_df = coef_df.reindex(coef_df["coefficient"].abs().sort_values(ascending=False).index)
    coef_df["color"] = ["#e74c3c" if c < 0 else "#2980b9" for c in coef_df["coefficient"]]

    fig, ax = plt.subplots(figsize=(10, max(6, len(coef_df) * 0.3)))
    sns.barplot(x="coefficient", y="feature", hue="color", data=coef_df,
                palette={"#e74c3c": "#e74c3c", "#2980b9": "#2980b9"},
                legend=False, ax=ax)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(title)
    ax.set_xlabel("Value")
    ax.set_ylabel("")
    _save(fig, "feature_importance.png")


def plot_cv_scores(model):
    if not hasattr(model, "cv_results_"):
        print("  Skipping CV score plot: not available for ensemble.")
        return

    results = pd.DataFrame(model.cv_results_)
    if "param_clf__C" not in results.columns:
        print("  Skipping CV score plot: no C parameter (tree model).")
        return

    results["clf__C"] = results["param_clf__C"].astype(float)

    fig, ax = plt.subplots(figsize=(8, 5))
    if "param_clf__solver" in results.columns:
        results["solver"] = results["param_clf__solver"].astype(str)
        for solver, grp in results.groupby("solver"):
            grp = grp.sort_values("clf__C")
            ax.plot(grp["clf__C"], grp["mean_test_score"], marker="o", label=solver)
            ax.fill_between(grp["clf__C"],
                            grp["mean_test_score"] - grp["std_test_score"],
                            grp["mean_test_score"] + grp["std_test_score"],
                            alpha=0.15)
    else:
        grp = results.sort_values("clf__C")
        ax.plot(grp["clf__C"], grp["mean_test_score"], marker="o")
        ax.fill_between(grp["clf__C"],
                        grp["mean_test_score"] - grp["std_test_score"],
                        grp["mean_test_score"] + grp["std_test_score"],
                        alpha=0.15)
    ax.set_xscale("log")
    ax.set_xlabel("C (inverse regularization strength)")
    ax.set_ylabel("Mean CV ROC-AUC")
    ax.set_title("Hyperparameter Tuning: C vs. ROC-AUC")
    ax.legend(title="Solver")
    _save(fig, "cv_scores.png")


def plot_all(model, X_test, y_test, feature_names: list = None):
    print("\n=== Generating plots ===")
    plot_confusion_matrix(model, X_test, y_test)
    plot_roc_curve(model, X_test, y_test)
    plot_calibration_curve(model, X_test, y_test)
    if feature_names:
        plot_feature_importance(model, feature_names)
    plot_cv_scores(model)
    print(f"All plots saved to {FIGURES_DIR}/")
