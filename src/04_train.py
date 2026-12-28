import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest
from sklearn.metrics import average_precision_score, confusion_matrix
from sklearn.calibration import CalibrationDisplay

from config import DATA_PROCESSED_DIR, FIGURES_DIR, RANDOM_STATE, COST_FN, COST_FP


def compute_cost(y_true, y_prob, threshold):
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    total_cost = fn * COST_FN + fp * COST_FP
    return total_cost, tp, fn, fp, tn


def find_best_threshold(y_true, y_prob):
    thresholds = np.unique(
        np.r_[0, y_prob, np.nextafter(1.0, 2.0)]
    )
    costs = [compute_cost(y_true, y_prob, t)[0] for t in thresholds]
    best_idx = int(np.argmin(costs))
    return thresholds[best_idx], costs[best_idx], thresholds, costs


if __name__ == "__main__":
    df = pd.read_parquet(DATA_PROCESSED_DIR / "baac_78_features.parquet")

    target = "grave"
    groups = df["Num_Acc"]
    drop_cols = ["Num_Acc", "annee", "grave"]
    X = df.drop(columns=drop_cols)
    y = df[target].values

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    train_val_idx, test_idx = next(gss1.split(X, y, groups=groups))

    X_train_val, y_train_val, groups_tv = X.iloc[train_val_idx], y[train_val_idx], groups.iloc[train_val_idx]
    X_test, y_test = X.iloc[test_idx], y[test_idx]

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=RANDOM_STATE)
    train_idx, val_idx = next(gss2.split(X_train_val, y_train_val, groups=groups_tv))

    X_train, y_train = X_train_val.iloc[train_idx], y_train_val[train_idx]
    X_val, y_val = X_train_val.iloc[val_idx], y_train_val[val_idx]

    print(f"Tailles splits -> Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False)),
        ]), cat_cols),
    ])

    models = {
        "GLM_Logistique": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Gradient_Boosting": HistGradientBoostingClassifier(
            max_depth=5, learning_rate=0.05, max_iter=200, random_state=RANDOM_STATE
        ),
    }

    baseline_pr_auc = y_val.mean()
    print(f"\nBaseline aléatoire PR-AUC (part cas graves Val) : {baseline_pr_auc:.4f}")

    results_val = {}
    plt.figure(figsize=(8, 5))

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        prob_val = pipe.predict_proba(X_val)[:, 1]

        pr_auc = average_precision_score(y_val, prob_val)
        best_t, best_cost, thresholds, costs = find_best_threshold(y_val, prob_val)

        results_val[name] = {"pipe": pipe, "pr_auc": pr_auc, "threshold": best_t, "cost": best_cost}
        print(
            f"[{name}] Val PR-AUC: {pr_auc:.4f} (x{pr_auc/baseline_pr_auc:.1f} vs hasard) "
            f"| Seuil optimal: {best_t:.4f}| Coût Val: {best_cost:,.0f} €"
        )
        plt.plot(thresholds, costs, label=f"{name} (min={best_cost:,.0f}€ @ {best_t:.4f})")

    plt.xlabel("Seuil de décision")
    plt.ylabel("Coût total sur Validation (€)")
    plt.title("Optimisation du seuil selon la matrice de coûts")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(FIGURES_DIR / "threshold_cost_curve.png", bbox_inches="tight", dpi=150)
    plt.close()

    best_model_name = min(results_val, key=lambda k: results_val[k]["cost"])
    best_entry = results_val[best_model_name]
    best_pipe = best_entry["pipe"]
    best_thresh = best_entry["threshold"]

    prob_test = best_pipe.predict_proba(X_test)[:, 1]
    test_pr_auc = average_precision_score(y_test, prob_test)
    test_cost, tp, fn, fp, tn = compute_cost(y_test, prob_test, best_thresh)

    print(f"\n=== ÉVALUATION FINALE SUR TEST ({best_model_name} @ seuil {best_thresh:.4f}) ===")
    print(f"Test PR-AUC          : {test_pr_auc:.4f} (Baseline hasard : {y_test.mean():.4f})")
    print(f"Coût total Test      : {test_cost:,.0f} €")
    print(f"Cas graves détectés  : {tp} / {tp + fn} ({tp / (tp + fn):.1%})")
    print(f"Cas graves manqués   : {fn}")
    print(f"Fausses alertes (FP) : {fp}")

    fig, ax = plt.subplots(figsize=(6, 6))
    CalibrationDisplay.from_predictions(y_test, prob_test, n_bins=10, ax=ax, name=best_model_name)
    ax.set_title("Calibration des probabilités (Test)")
    plt.savefig(FIGURES_DIR / "calibration_curve.png", bbox_inches="tight", dpi=150)
    plt.close()

    X_train_trans = best_pipe.named_steps["prep"].transform(X_train)
    X_test_trans = best_pipe.named_steps["prep"].transform(X_test)
    feature_names = best_pipe.named_steps["prep"].get_feature_names_out()

    iso = IsolationForest(contamination=0.01, random_state=RANDOM_STATE)
    iso.fit(X_train_trans)
    anomaly_scores = iso.decision_function(X_test_trans)

    test_anomalies = X_test.copy()
    test_anomalies["grave_reel"] = y_test
    test_anomalies["prob_predite"] = prob_test
    test_anomalies["anomaly_score"] = anomaly_scores
    print("\n=== TOP 3 CAS ATYPIQUES (Isolation Forest sur Test) ===")
    print(test_anomalies.sort_values("anomaly_score").head(3).to_string())

    explainer = shap.Explainer(best_pipe.named_steps["clf"], X_train_trans)
    shap_values = explainer(X_test_trans)

    plt.figure()
    shap.summary_plot(shap_values, X_test_trans, feature_names=feature_names, max_display=12, show=False)
    plt.savefig(FIGURES_DIR / "shap_summary.png", bbox_inches="tight", dpi=150)
    plt.close()

    test_results = X_test.copy()
    test_results["grave_reel"] = y_test
    test_results["prob_predite"] = prob_test
    sorted_test = test_results.sort_values("prob_predite", ascending=False)

    print("\n=== TOP 5 PROBABILITÉS LES PLUS HAUTES (TEST) ===")
    print(sorted_test.head(5)[["prob_predite", "grave_reel", "age", "catu", "catv", "secu1", "vma", "agg"]].to_string())

    print("\n=== TOP 5 PROBABILITÉS LES PLUS BASSES (TEST) ===")
    print(sorted_test.tail(5)[["prob_predite", "grave_reel", "age", "catu", "catv", "secu1", "vma", "agg"]].to_string())
