import json
import os
import sys
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

from src.features import (
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    ORDINAL_CATEGORIES,
    ORDINAL_COLS,
    RAW_INPUT_COLS,
    TelcoFeatureBuilder,
)

DATA_PATH = os.path.join(PROJECT_DIR, "data", "telco_churn.csv")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def build_preprocessor():
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    ord_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ordinal", OrdinalEncoder(categories=ORDINAL_CATEGORIES)),
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", num_pipe, NUMERIC_COLS),
        ("ord", ord_pipe, ORDINAL_COLS),
        ("cat", cat_pipe, CATEGORICAL_COLS),
    ])


def plot_eda(df):
    sns.set_theme(style="whitegrid")

    # 1. Distribusi kelas target
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    counts = df["Churn"].value_counts()
    axes[0].bar(counts.index, counts.values, color=["#2b6cb0", "#dd6b20"])
    axes[0].set_title("Distribusi Status Churn Pelanggan")
    axes[0].set_ylabel("Jumlah Pelanggan")
    axes[0].set_ylim(0, 6200)
    for idx, val in enumerate(counts.values):
        axes[0].text(idx, val + 80, f"{val}\n({val/len(df):.1%})", ha="center", fontsize=9)

    # 2. Tingkat churn per jenis kontrak
    contract_order = ["Month-to-month", "One year", "Two year"]
    ct = df.groupby("Contract")["Churn_bin"].mean().reindex(contract_order) * 100
    axes[1].bar(ct.index, ct.values, color=["#c53030", "#d69e2e", "#2f855a"])
    axes[1].set_title("Persentase Churn Menurut Jenis Kontrak")
    axes[1].set_ylabel("Tingkat Churn (%)")
    axes[1].set_ylim(0, 52)
    for idx, val in enumerate(ct.values):
        axes[1].text(idx, val + 1.2, f"{val:.1f}%", ha="center", fontsize=9)

    # 3. Distribusi lama berlangganan (tenure)
    sns.kdeplot(data=df, x="tenure", hue="Churn", fill=True, common_norm=False, ax=axes[2],
                palette={"No": "#2b6cb0", "Yes": "#dd6b20"})
    axes[2].set_title("Distribusi Lama Berlangganan (Bulan)")
    axes[2].set_xlabel("Tenure (bulan)")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "eda_ringkasan.png"), dpi=180)
    plt.close()


def run_imbalance_experiment(X_train, y_train, cv):
    """Bandingkan baseline tanpa resampling, SMOTE (hanya di train fold), dan class_weight."""
    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "pr_auc": "average_precision",
    }

    configs = {
        "LogisticRegression (Baseline)": Pipeline([
            ("features", TelcoFeatureBuilder()),
            ("prep", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "LogisticRegression + SMOTE": ImbPipeline([
            ("features", TelcoFeatureBuilder()),
            ("prep", build_preprocessor()),
            ("smote", SMOTE(random_state=42)),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "LogisticRegression (class_weight=balanced)": Pipeline([
            ("features", TelcoFeatureBuilder()),
            ("prep", build_preprocessor()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
    }

    rows = []
    for name, pipe in configs.items():
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        rows.append({
            "strategi": name,
            "cv_precision": round(float(res["test_precision"].mean()), 4),
            "cv_recall": round(float(res["test_recall"].mean()), 4),
            "cv_f1": round(float(res["test_f1"].mean()), 4),
            "cv_f1_std": round(float(res["test_f1"].std()), 4),
            "cv_pr_auc": round(float(res["test_pr_auc"].mean()), 4),
        })
    return pd.DataFrame(rows)


def main():
    df = pd.read_csv(DATA_PATH)
    df["Churn_bin"] = (df["Churn"] == "Yes").astype(int)
    df["TotalCharges_num"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    plot_eda(df)

    X = df[RAW_INPUT_COLS].copy()
    y = df["Churn_bin"].copy()

    # Split stratified 80:20 lebih awal untuk mencegah data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    print("=== 1. Eksperimen Penanganan Imbalanced Data (5-Fold CV pada Train) ===")
    imb_df = run_imbalance_experiment(X_train, y_train, cv)
    print(imb_df.to_string(index=False))
    imb_df.to_csv(os.path.join(OUTPUT_DIR, "imbalance_comparison.csv"), index=False)

    # Uji 4 model utama + tuning sistematis (budget percobaan sebanding: 12-16 konfigurasi)
    scoring = {
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "accuracy": "accuracy",
    }

    # Setiap model menggunakan pipeline penuh agar preprocessing & SMOTE (bila diuji) selalu di dalam fold CV
    candidates = [
        (
            "Decision Tree",
            ImbPipeline([
                ("features", TelcoFeatureBuilder()),
                ("prep", build_preprocessor()),
                ("model", DecisionTreeClassifier(random_state=42)),
            ]),
            {
                "model__max_depth": [3, 5, 7, 10],
                "model__min_samples_leaf": [10, 20, 40],
                "model__class_weight": [None, "balanced"],
            },
            "grid",
        ),
        (
            "SVM",
            ImbPipeline([
                ("features", TelcoFeatureBuilder()),
                ("prep", build_preprocessor()),
                ("model", SVC(probability=False, random_state=42)),
            ]),
            {
                "model__kernel": ["linear", "rbf"],
                "model__C": [0.1, 1.0, 10.0],
                "model__gamma": ["scale", 0.01],
                "model__class_weight": ["balanced"],
            },
            "grid",
        ),
        (
            "Random Forest",
            ImbPipeline([
                ("features", TelcoFeatureBuilder()),
                ("prep", build_preprocessor()),
                ("model", RandomForestClassifier(random_state=42, n_jobs=-1)),
            ]),
            {
                "model__n_estimators": [150, 300],
                "model__max_depth": [6, 10, 14, None],
                "model__min_samples_leaf": [5, 10, 20],
                "model__class_weight": ["balanced", "balanced_subsample"],
            },
            "random",
        ),
        (
            "Gradient Boosting",
            ImbPipeline([
                ("features", TelcoFeatureBuilder()),
                ("prep", build_preprocessor()),
                ("smote", SMOTE(random_state=42)),
                ("model", GradientBoostingClassifier(random_state=42)),
            ]),
            {
                "model__n_estimators": [100, 150, 200],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
                "model__subsample": [0.8, 1.0],
            },
            "random",
        ),
    ]

    cv_summary = []
    tuned_models = {}

    print("\n=== 2. Komparasi dan Tuning 4 Model (Stratified 5-Fold CV) ===")
    for name, pipe, params, method in candidates:
        t0 = time.time()
        if method == "grid":
            search = GridSearchCV(
                pipe, param_grid=params, cv=cv, scoring=scoring, refit="f1", n_jobs=-1
            )
        else:
            search = RandomizedSearchCV(
                pipe, param_distributions=params, n_iter=16, cv=cv,
                scoring=scoring, refit="f1", random_state=42, n_jobs=-1
            )
        search.fit(X_train, y_train)
        elapsed = time.time() - t0
        best_idx = search.best_index_
        cv_res = search.cv_results_

        row = {
            "model": name,
            "cv_f1_mean": round(float(cv_res["mean_test_f1"][best_idx]), 4),
            "cv_f1_std": round(float(cv_res["std_test_f1"][best_idx]), 4),
            "cv_recall_mean": round(float(cv_res["mean_test_recall"][best_idx]), 4),
            "cv_precision_mean": round(float(cv_res["mean_test_precision"][best_idx]), 4),
            "cv_pr_auc_mean": round(float(cv_res["mean_test_pr_auc"][best_idx]), 4),
            "cv_roc_auc_mean": round(float(cv_res["mean_test_roc_auc"][best_idx]), 4),
            "cv_acc_mean": round(float(cv_res["mean_test_accuracy"][best_idx]), 4),
            "tuning_time_sec": round(elapsed, 2),
            "best_params": json.dumps(search.best_params_),
        }
        cv_summary.append(row)
        best_est = search.best_estimator_
        if name == "SVM":
            best_est.set_params(model__probability=True)
        tuned_models[name] = best_est
        print(f"{name:18s} | CV F1={row['cv_f1_mean']:.4f} ± {row['cv_f1_std']:.4f} | "
              f"Recall={row['cv_recall_mean']:.4f} | PR-AUC={row['cv_pr_auc_mean']:.4f} | "
              f"Time={row['tuning_time_sec']}s")
        print(f"   Best params: {search.best_params_}")

    cv_df = pd.DataFrame(cv_summary)
    cv_df.to_csv(os.path.join(OUTPUT_DIR, "model_cv_comparison.csv"), index=False)

    # Uji juga Gradient Boosting tanpa SMOTE sebagai pembanding adil apakah SMOTE membantu GB
    gb_no_smote = RandomizedSearchCV(
        ImbPipeline([
            ("features", TelcoFeatureBuilder()),
            ("prep", build_preprocessor()),
            ("model", GradientBoostingClassifier(random_state=42)),
        ]),
        param_distributions={
            "model__n_estimators": [100, 150, 200],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [2, 3, 4],
            "model__subsample": [0.8, 1.0],
        },
        n_iter=16, cv=cv, scoring=scoring, refit="f1", random_state=42, n_jobs=-1
    )
    gb_no_smote.fit(X_train, y_train)
    idx_ns = gb_no_smote.best_index_
    print(f"\nCek pembanding Gradient Boosting tanpa SMOTE: "
          f"CV F1={gb_no_smote.cv_results_['mean_test_f1'][idx_ns]:.4f}, "
          f"Recall={gb_no_smote.cv_results_['mean_test_recall'][idx_ns]:.4f}, "
          f"PR-AUC={gb_no_smote.cv_results_['mean_test_pr_auc'][idx_ns]:.4f}")

    # Hitung skor terbobot (Pertemuan 15 Slide 13-14: F1 vs Interpretability skala 1-5)
    interp_scores = {
        "Decision Tree": 5.0,
        "SVM": 2.0,
        "Random Forest": 3.0,
        "Gradient Boosting": 2.5,
    }
    weighted_rows = []
    for _, r in cv_df.iterrows():
        m = r["model"]
        f1_v = r["cv_f1_mean"]
        i_norm = interp_scores[m] / 5.0
        weighted_rows.append({
            "model": m,
            "cv_f1": f1_v,
            "interpretability_1_5": interp_scores[m],
            "skor_70_30": round(0.7 * f1_v + 0.3 * i_norm, 4),
            "skor_90_10": round(0.9 * f1_v + 0.1 * i_norm, 4),
            "skor_100_0": round(1.0 * f1_v, 4),
        })
    w_df = pd.DataFrame(weighted_rows)
    print("\n=== 3. Analisis Trade-off Performa vs Interpretability ===")
    print(w_df.to_string(index=False))
    w_df.to_csv(os.path.join(OUTPUT_DIR, "weighted_selection.csv"), index=False)

    # Pilih model terbaik berdasarkan skor CV F1 & PR-AUC tertinggi (tetap sebelum menyentuh test set)
    best_model_name = cv_df.sort_values(by=["cv_f1_mean", "cv_pr_auc_mean"], ascending=False).iloc[0]["model"]
    best_pipe = tuned_models[best_model_name]

    # Optimasi threshold pada CV train (out-of-fold) agar test set tetap bersih
    oof_probs = cross_val_predict(best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    thresholds = np.arange(0.30, 0.71, 0.05)
    th_rows = []
    for th in thresholds:
        pred_th = (oof_probs >= th).astype(int)
        th_rows.append({
            "threshold": round(float(th), 2),
            "cv_precision": round(float(precision_score(y_train, pred_th)), 4),
            "cv_recall": round(float(recall_score(y_train, pred_th)), 4),
            "cv_f1": round(float(f1_score(y_train, pred_th)), 4),
        })
    th_df = pd.DataFrame(th_rows)
    print(f"\n=== 4. Tuning Threshold OOF CV untuk {best_model_name} ===")
    print(th_df.to_string(index=False))
    th_df.to_csv(os.path.join(OUTPUT_DIR, "threshold_cv_analysis.csv"), index=False)

    best_th = float(th_df.sort_values(by="cv_f1", ascending=False).iloc[0]["threshold"])
    print(f"Model terpilih (berdasarkan CV): {best_model_name} | Threshold optimal CV: {best_th:.2f}")

    # Refit final di seluruh X_train
    best_pipe.fit(X_train, y_train)

    # Evaluasi FINAL SATU KALI pada X_test untuk seluruh kandidat
    print("\n=== 5. Evaluasi Final pada Test Set (1.409 sampel) ===")
    test_rows = []
    fig_roc, ax_roc = plt.subplots(figsize=(6.5, 5))
    fig_pr, ax_pr = plt.subplots(figsize=(6.5, 5))

    for name, pipe in tuned_models.items():
        pipe.fit(X_train, y_train)
        prob_test = pipe.predict_proba(X_test)[:, 1]
        pred_default = (prob_test >= 0.50).astype(int)
        test_rows.append({
            "model": name,
            "test_f1": round(float(f1_score(y_test, pred_default)), 4),
            "test_recall": round(float(recall_score(y_test, pred_default)), 4),
            "test_precision": round(float(precision_score(y_test, pred_default)), 4),
            "test_pr_auc": round(float(average_precision_score(y_test, prob_test)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, prob_test)), 4),
            "test_accuracy": round(float(accuracy_score(y_test, pred_default)), 4),
        })
        fpr, tpr, _ = roc_curve(y_test, prob_test)
        ax_roc.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, prob_test):.3f})")
        prec_c, rec_c, _ = precision_recall_curve(y_test, prob_test)
        ax_pr.plot(rec_c, prec_c, label=f"{name} (PR-AUC = {average_precision_score(y_test, prob_test):.3f})")

    test_df = pd.DataFrame(test_rows)
    print(test_df.to_string(index=False))
    test_df.to_csv(os.path.join(OUTPUT_DIR, "model_test_comparison.csv"), index=False)

    ax_roc.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Acak (AUC = 0.500)")
    ax_roc.set_title("Kurva ROC pada Test Set")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.legend(loc="lower right", fontsize=8)
    fig_roc.tight_layout()
    fig_roc.savefig(os.path.join(OUTPUT_DIR, "roc_curve_test.png"), dpi=180)
    plt.close(fig_roc)

    prevalence = y_test.mean()
    ax_pr.axhline(prevalence, color="gray", linestyle="--", label=f"Baseline prevalensi ({prevalence:.2f})")
    ax_pr.set_title("Kurva Precision-Recall pada Test Set")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(loc="upper right", fontsize=8)
    fig_pr.tight_layout()
    fig_pr.savefig(os.path.join(OUTPUT_DIR, "pr_curve_test.png"), dpi=180)
    plt.close(fig_pr)

    # Bar chart komparasi F1 CV vs Test
    merged = cv_df[["model", "cv_f1_mean"]].merge(test_df[["model", "test_f1"]], on="model")
    x_pos = np.arange(len(merged))
    w = 0.35
    fig_cmp, ax_cmp = plt.subplots(figsize=(8, 4.8))
    b1 = ax_cmp.bar(x_pos - w/2, merged["cv_f1_mean"], w, label="F1 CV (5-Fold)", color="#2b6cb0")
    b2 = ax_cmp.bar(x_pos + w/2, merged["test_f1"], w, label="F1 Test Set", color="#dd6b20")
    ax_cmp.set_xticks(x_pos)
    ax_cmp.set_xticklabels(merged["model"])
    ax_cmp.set_ylim(0.45, 0.75)
    ax_cmp.set_ylabel("F1-Score (Kelas Churn)")
    ax_cmp.set_title("Perbandingan F1-Score CV vs Test Set Empat Model")
    ax_cmp.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_cmp.text(bar.get_x() + bar.get_width()/2, h + 0.005, f"{h:.3f}", ha="center", fontsize=8)
    fig_cmp.tight_layout()
    fig_cmp.savefig(os.path.join(OUTPUT_DIR, "model_comparison_f1.png"), dpi=180)
    plt.close(fig_cmp)

    # Evaluasi model terbaik dengan threshold terkunci dari CV
    best_probs_test = best_pipe.predict_proba(X_test)[:, 1]
    best_pred_th = (best_probs_test >= best_th).astype(int)
    cm = confusion_matrix(y_test, best_pred_th)
    print(f"\nConfusion Matrix {best_model_name} (threshold={best_th:.2f}):\n{cm}")
    print(
        f"Test @ threshold {best_th:.2f} -> "
        f"Precision={precision_score(y_test, best_pred_th):.4f}, "
        f"Recall={recall_score(y_test, best_pred_th):.4f}, "
        f"F1={f1_score(y_test, best_pred_th):.4f}, "
        f"Accuracy={accuracy_score(y_test, best_pred_th):.4f}"
    )

    fig_cm, ax_cm = plt.subplots(figsize=(5, 4.2))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Tidak Churn (0)", "Churn (1)"],
        yticklabels=["Tidak Churn (0)", "Churn (1)"],
        ax=ax_cm
    )
    ax_cm.set_xlabel("Prediksi Model")
    ax_cm.set_ylabel("Label Aktual")
    ax_cm.set_title(f"Confusion Matrix {best_model_name} (Threshold {best_th:.2f})")
    fig_cm.tight_layout()
    fig_cm.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_best.png"), dpi=180)
    plt.close(fig_cm)

    # Learning Curve model terbaik (Pertemuan 2 Slide 22 & 24)
    train_sizes, train_scores, val_scores = learning_curve(
        best_pipe, X_train, y_train, cv=cv, scoring="f1",
        train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1
    )
    fig_lc, ax_lc = plt.subplots(figsize=(6.5, 4.5))
    ax_lc.plot(train_sizes, train_scores.mean(axis=1), "o-", color="#2b6cb0", label="Training F1")
    ax_lc.plot(train_sizes, val_scores.mean(axis=1), "o-", color="#dd6b20", label="Validation (CV) F1")
    ax_lc.set_title(f"Learning Curve - {best_model_name}")
    ax_lc.set_xlabel("Jumlah Sampel Latih")
    ax_lc.set_ylabel("F1-Score")
    ax_lc.set_ylim(0.45, 0.85)
    ax_lc.legend()
    fig_lc.tight_layout()
    fig_lc.savefig(os.path.join(OUTPUT_DIR, "learning_curve_best.png"), dpi=180)
    plt.close(fig_lc)

    # Feature importance (bila tersedia pada tree/ensemble)
    prep_fitted = best_pipe.named_steps["prep"]
    feature_names = prep_fitted.get_feature_names_out()
    model_step = best_pipe.named_steps["model"]
    top_features = []
    if hasattr(model_step, "feature_importances_"):
        imp = pd.Series(model_step.feature_importances_, index=feature_names).sort_values(ascending=False)
        top_features = [{"feature": k, "importance": round(float(v), 4)} for k, v in imp.head(12).items()]
        fig_fi, ax_fi = plt.subplots(figsize=(7.5, 4.8))
        imp.head(10).sort_values().plot(kind="barh", color="#2b6cb0", ax=ax_fi)
        ax_fi.set_title(f"10 Fitur Terpenting - {best_model_name}")
        ax_fi.set_xlabel("Relative Importance")
        fig_fi.tight_layout()
        fig_fi.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=180)
        plt.close(fig_fi)

    # Error analysis: contoh FN dan FP pada Test Set
    err_df = X_test.copy()
    err_df["actual"] = y_test.values
    err_df["pred"] = best_pred_th
    err_df["prob_churn"] = np.round(best_probs_test, 4)
    fn_cases = err_df[(err_df["actual"] == 1) & (err_df["pred"] == 0)].sort_values("prob_churn").head(5)
    fp_cases = err_df[(err_df["actual"] == 0) & (err_df["pred"] == 1)].sort_values("prob_churn", ascending=False).head(5)
    fn_cases.to_csv(os.path.join(OUTPUT_DIR, "error_analysis_fn.csv"), index=False)
    fp_cases.to_csv(os.path.join(OUTPUT_DIR, "error_analysis_fp.csv"), index=False)

    # Simpan pipeline penuh dan metadata untuk aplikasi Streamlit
    model_path = os.path.join(MODEL_DIR, "model_terbaik.pkl")
    joblib.dump(best_pipe, model_path)

    # Simpan statistik referensi train untuk pemantauan drift sederhana di Streamlit
    train_num_check = TelcoFeatureBuilder().transform(X_train)
    meta = {
        "best_model_name": best_model_name,
        "decision_threshold": best_th,
        "test_metrics_at_threshold": {
            "precision": round(float(precision_score(y_test, best_pred_th)), 4),
            "recall": round(float(recall_score(y_test, best_pred_th)), 4),
            "f1": round(float(f1_score(y_test, best_pred_th)), 4),
            "accuracy": round(float(accuracy_score(y_test, best_pred_th)), 4),
            "pr_auc": round(float(average_precision_score(y_test, best_probs_test)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, best_probs_test)), 4),
            "confusion_matrix": cm.tolist(),
        },
        "train_reference_stats": {
            "tenure_mean": round(float(train_num_check["tenure"].mean()), 2),
            "tenure_std": round(float(train_num_check["tenure"].std()), 2),
            "monthly_mean": round(float(train_num_check["MonthlyCharges"].mean()), 2),
            "monthly_std": round(float(train_num_check["MonthlyCharges"].std()), 2),
            "churn_prevalence_train": round(float(y_train.mean()), 4),
        },
        "top_features": top_features,
    }
    with open(os.path.join(MODEL_DIR, "model_info.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"\nModel tersimpan di: {model_path}")
    print("Selesai.")


if __name__ == "__main__":
    main()
