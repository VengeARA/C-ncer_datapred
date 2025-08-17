# %% Phase 1; Fixing data
import streamlit as st
import pandas as pd
import io
import os

st.set_page_config(page_title="C@ncer Model Prediction", page_icon="🎗️", layout="centered")

st.title("Phase 1: Fixing Data")

PATH = "/Users/sid/Desktop/Kaggle_Competitions/Cancer/Cancer_Data.csv"

st.title("C@ncer Dataset Analysis (Streamlit)")

# quick file check
if not os.path.exists(PATH):
    st.error(f"File not found: {PATH}")
    st.stop()

# load
df = pd.read_csv(PATH)

st.subheader("Shape")
st.write(df.shape)

st.subheader("Columns")
st.write(df.columns.tolist())

st.subheader("First 5 rows")
st.dataframe(df.head())

# Save first 20 rows into a new CSV



st.subheader("Info (dtypes / non-null counts)")
buf = io.StringIO()
df.info(buf=buf)
s = buf.getvalue()
st.text(s)

st.subheader("Summary statistics")
st.write(df.describe(include="all"))

st.subheader("Missing values (per column)")
miss = df.isnull().sum().sort_values(ascending=False)
if miss.sum() == 0:
    st.write("No missing values found ✅")
else:
    st.table(miss[miss > 0])

# --- Try to auto-detect a target column (common names and binary columns) ---
def detect_target(df):
    common = ["diagnosis", "target", "label", "class", "status"]
    for c in common:
        if c in df.columns:
            return c
    # object columns often hold 'M'/'B' or 'Malignant'/'Benign'
    for c in df.columns:
        if df[c].dtype == "object":
            vals = set(map(str, df[c].dropna().unique()))
            if vals <= {"M", "B"} or vals <= {"m", "b"} or vals <= {"Malignant", "Benign", "malignant", "benign"}:
                return c
    # fallback: any column with exactly 2 unique values
    for c in df.columns:
        if df[c].nunique(dropna=True) == 2:
            return c
    return None

target_col = detect_target(df)
if target_col:
    st.subheader(f"Detected target: `{target_col}`")
    vc = df[target_col].value_counts(dropna=False)
    st.write(vc)
    st.bar_chart(vc)
else:
    st.info("No obvious target column detected. If you have one, set `target_col = 'your_column_name'` in the code.")


# %% Phase 2: Data Analysis


import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA



# --- Replace / fallback paths ---
DEFAULT_PATHS = [
    "/mnt/data/2025-08-17T13-45_export.csv",
    "/Users/sid/Desktop/Kaggle_Competitions/Cancer/Cancer_Data.csv",
    "Cancer_Data.csv"
]

def load_first_available(paths):
    for p in paths:
        try:
            df = pd.read_csv(p)
            return df, p
        except Exception:
            continue
    st.error("No file found. Place your CSV in one of the fallback paths or change DEFAULT_PATHS.")
    st.stop()

df, used_path = load_first_available(DEFAULT_PATHS)
st.sidebar.markdown(f"**Loaded file:** `{used_path}`")

# basic cleanup: drop completely-empty columns
df = df.loc[:, df.notna().any(axis=0)]

# detect target column (common names or 2-class columns)
def detect_target(df):
    common = ["diagnosis", "target", "label", "class", "status"]
    for c in common:
        if c in df.columns:
            return c
    # object with typical M/B
    for c in df.columns:
        if df[c].dtype == "object":
            vals = set(map(str, df[c].dropna().unique()))
            if vals <= {"M","B"} or vals <= {"m","b"} or vals <= {"Malignant","Benign","malignant","benign"}:
                return c
    # numeric columns with exactly 2 unique values
    for c in df.columns:
        if df[c].nunique(dropna=True) == 2:
            return c
    return None

target_col = detect_target(df)
numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

st.title("Phase 2 — Deeper, Unique Analysis")
st.markdown("Mixed charts, tables and dimensionality plots.")

# top row: basic cards
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", df.shape[0])
c2.metric("Columns", df.shape[1])
c3.metric("Numeric features", len(numeric_cols))
c4.metric("Detected target", target_col if target_col else "None")

# show a small feature summary table (median, iqr, outliers)
with st.expander("Feature summary table (median, IQR, outlier counts)"):
    stats = []
    for col in numeric_cols:
        s = df[col].dropna()
        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = s[(s < q1 - 1.5*iqr) | (s > q3 + 1.5*iqr)].count()
        stats.append((col, s.median(), s.mean(), s.std(), iqr, outliers))
    stats_df = pd.DataFrame(stats, columns=["feature","median","mean","std","IQR","outlier_count"]).sort_values("outlier_count", ascending=False)
    st.dataframe(stats_df.head(20))

# choose features to visualize (allow user control)
st.sidebar.markdown("### Plot controls")
feature_x = st.sidebar.selectbox("Feature X (scatter, kde)", numeric_cols[:10], index=0)
feature_y = st.sidebar.selectbox("Feature Y (scatter, kde)", numeric_cols[:10], index=1)
top_k = st.sidebar.slider("Top K numeric features for grid charts", 4, min(12, len(numeric_cols)), 8)

# ---- 10+ unique visualizations ----
# 1) Horizontal bar: top features by variance
st.subheader("1) Top features by variance (horizontal bar)")
var_df = df[numeric_cols].var().sort_values(ascending=False).head(top_k)
fig1, ax1 = plt.subplots(figsize=(8, max(2, top_k*0.35)))
var_df.plot.barh(ax=ax1)
ax1.set_xlabel("Variance")
st.pyplot(fig1)

# 2) Small multiple histograms (grid)
st.subheader("2) Small multiples — Histograms (first K numeric features)")
cols = numeric_cols[:top_k]
ncols = 4
nrows = int(np.ceil(len(cols)/ncols))
fig2, axes = plt.subplots(nrows, ncols, figsize=(14, nrows*2.2))
axes = axes.flatten()
for i, col in enumerate(cols):
    sns.histplot(df[col].dropna(), ax=axes[i], kde=True)
    axes[i].set_title(col)
for j in range(i+1, len(axes)):
    axes[j].axis("off")
plt.tight_layout()
st.pyplot(fig2)

# 3) Boxplot grid (by detected target) — shows spread & outliers
if target_col:
    st.subheader("3) Boxplot grid (grouped by target) — first 8 numeric features")
    sample_cols = numeric_cols[:8]
    fig3, axes3 = plt.subplots(2,4, figsize=(16,7))
    axes3 = axes3.flatten()
    for i, col in enumerate(sample_cols):
        sns.boxplot(x=df[target_col], y=df[col], ax=axes3[i])
        axes3[i].set_title(col)
    plt.tight_layout()
    st.pyplot(fig3)

# 4) Violin + swarm combo for one feature
st.subheader("4) Violin + swarm for a single feature")
fig4, ax4 = plt.subplots(figsize=(6,4))
sns.violinplot(x=target_col if target_col else np.zeros(len(df)), y=feature_x, data=df, inner=None, ax=ax4)
sns.swarmplot(x=target_col if target_col else np.zeros(len(df)), y=feature_x, data=df, size=3, color="k", alpha=0.6, ax=ax4)
ax4.set_xlabel(target_col if target_col else "")
st.pyplot(fig4)

# 5) 2D KDE / density contour (feature_x vs feature_y)
st.subheader("5) 2D density (KDE) with marginal histograms")
fig5 = plt.figure(figsize=(7,6))
grid = sns.jointplot(x=feature_x, y=feature_y, data=df, kind="kde", height=7)
st.pyplot(grid.fig)

# 6) Pairwise scatter matrix for top 4 features but colored by target
st.subheader("6) Pairwise scatter (subset)")
pair_cols = numeric_cols[:4]
if target_col:
    pair_df = df[pair_cols + [target_col]].dropna()
    grid6 = sns.pairplot(pair_df, hue=target_col, corner=True, plot_kws={"s":20, "alpha":0.6})
    st.pyplot(grid6.fig)
else:
    st.info("No target detected — pairplot skipped")

# 7) Correlation heatmap (show top correlated pairs table beside it)
st.subheader("7) Correlation heatmap (top correlated pairs)")

# full absolute correlation matrix
corr = df[numeric_cols].corr().abs()

# extract top correlated pairs
top_pairs = (
    corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        .stack()
        .sort_values(ascending=False)
        .head(10)
)

# get unique features from these top pairs
top_features = list(set(top_pairs.index.get_level_values(0)) | set(top_pairs.index.get_level_values(1)))

col7a, col7b = st.columns([2,1])
with col7a:
    fig7, ax7 = plt.subplots(figsize=(8,6))
    sns.heatmap(corr.loc[top_features, top_features], annot=True, cmap="vlag", center=0, ax=ax7)
    ax7.set_title("Correlation (top features only)")
    st.pyplot(fig7)

with col7b:
    st.write("Top 10 absolute correlations")
    st.table(
        top_pairs.rename_axis(["feature_a","feature_b"])
                 .reset_index()
                 .rename(columns={0:"abs_corr"})
    )


# 8) Scatter with linear fit + residuals histogram
st.subheader("8) Scatter + linear fit and residual distribution")
x = df[feature_x].dropna()
y = df[feature_y].loc[x.index].dropna()
# align indices
xy = pd.concat([x,y], axis=1).dropna()
if len(xy) > 2:
    sns.regplot(x=xy.iloc[:,0], y=xy.iloc[:,1])
    plt.title(f"{feature_x} vs {feature_y} (regression)")
    st.pyplot(plt.gcf())
    # residuals
    preds = np.poly1d(np.polyfit(xy.iloc[:,0], xy.iloc[:,1], 1))(xy.iloc[:,0])
    resid = xy.iloc[:,1] - preds
    fig8b, ax8b = plt.subplots(figsize=(6,2.5))
    sns.histplot(resid, kde=True, ax=ax8b)
    ax8b.set_title("Residuals")
    st.pyplot(fig8b)
else:
    st.write("Not enough data for regression.")

# 9) PCA 2D projection colored by target (dimensionality reduction)
if len(numeric_cols) >= 3:
    st.subheader("9) PCA (2D) projection of numeric features")
    clean = df[numeric_cols].dropna()
    pca = PCA(n_components=2)
    pca_trans = pca.fit_transform(clean)
    pca_df = pd.DataFrame(pca_trans, columns=["PC1","PC2"])
    # align with target if present
    if target_col:
        pca_df[target_col] = df[target_col].loc[clean.index].values
    fig9, ax9 = plt.subplots(figsize=(7,5))
    if target_col:
        sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue=target_col, alpha=0.8, s=40)
    else:
        sns.scatterplot(data=pca_df, x="PC1", y="PC2", alpha=0.8, s=40)
    ax9.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax9.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    st.pyplot(fig9)

# 10) Empirical CDFs (ECDF) by class for a chosen feature
st.subheader("10) ECDF by class (cumulative distribution)")
def ecdf(series):
    x = np.sort(series.dropna())
    y = np.arange(1, len(x)+1) / len(x)
    return x, y

fig10, ax10 = plt.subplots(figsize=(6,4))
if target_col:
    for cls in df[target_col].dropna().unique():
        x,y = ecdf(df.loc[df[target_col]==cls, feature_x])
        ax10.step(x, y, where='post', label=str(cls))
    ax10.legend()
    ax10.set_title(f"ECDF of {feature_x} by {target_col}")
else:
    x,y = ecdf(df[feature_x])
    ax10.step(x,y, where='post')
st.pyplot(fig10)

# 11) Radar chart of mean profile per class (normalized) — useful quick fingerprint
st.subheader("11) Mean feature radar per class (fingerprint)")
radar_features = numeric_cols[:6]
means = df.groupby(target_col)[radar_features].mean().dropna() if target_col else None
if means is not None and not means.empty:
    # normalize to [0,1]
    norm = (means - means.min()) / (means.max() - means.min())
    angles = np.linspace(0, 2*np.pi, len(radar_features), endpoint=False).tolist()
    angles += angles[:1]
    fig11 = plt.figure(figsize=(6,6))
    ax11 = fig11.add_subplot(111, polar=True)
    for idx in norm.index:
        vals = norm.loc[idx].tolist()
        vals += vals[:1]
        ax11.plot(angles, vals, label=str(idx))
        ax11.fill(angles, vals, alpha=0.1)
    ax11.set_xticks(angles[:-1])
    ax11.set_xticklabels(radar_features)
    ax11.set_title("Normalized mean profile by class")
    ax11.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    st.pyplot(fig11)
else:
    st.info("Radar chart requires a detected target with at least 2 classes.")

# --- Additional tables / download ---
st.markdown("---")
col_a, col_b = st.columns(2)
with col_a:
    st.subheader("Feature correlation snapshot (top 12)")
    st.dataframe(corr.mean().sort_values(ascending=False).head(12).to_frame("mean_abs_corr"))
with col_b:
    st.subheader("Sample of first 20 rows")
    st.dataframe(df.head(20))

# download first 20 rows button
csv20 = df.head(20).to_csv(index=False).encode()
st.download_button("Download first 20 rows (CSV)", data=csv20, file_name="Cancer_Data_sample_20.csv", mime="text/csv")

st.success("Phase 2 EDA complete — 11 visual components (various charts/tables).")


# %% Phase 3: Model training & prediction
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve, auc
)

import base64

st.markdown("---")
st.header("Phase 3 — Model training & prediction")

# reload df if not present
try:
    df
except NameError:
    DEFAULT_PATHS = [
        "/mnt/data/2025-08-17T13-45_export.csv",
        "/Users/sid/Desktop/Kaggle_Competitions/Cancer/Cancer_Data.csv",
        "Cancer_Data.csv"
    ]
    for p in DEFAULT_PATHS:
        try:
            df = pd.read_csv(p)
            break
        except Exception:
            df = None
    if df is None:
        st.error("Dataset not found. Put CSV in DEFAULT_PATHS or ensure df exists.")
        st.stop()

# detect / prepare target again (robust)
if 'target_col' not in globals() or target_col is None:
    # simple detector (same as before)
    def detect_target_local(df):
        common = ["diagnosis", "target", "label", "class", "status"]
        for c in common:
            if c in df.columns:
                return c
        for c in df.columns:
            if df[c].dtype == "object":
                vals = set(map(str, df[c].dropna().unique()))
                if vals <= {"M","B"} or vals <= {"m","b"} or vals <= {"Malignant","Benign","malignant","benign"}:
                    return c
        for c in df.columns:
            if df[c].nunique(dropna=True) == 2:
                return c
        return None
    target_col = detect_target_local(df)

if target_col is None:
    st.error("No binary target detected. Set `target_col = 'your_column'` in the script and rerun.")
    st.stop()

st.write(f"Detected target column: **{target_col}**")

# encode target if necessary
y_raw = df[target_col].copy()
if y_raw.dtype == 'object':
    le_target = LabelEncoder()
    y = le_target.fit_transform(y_raw.fillna("NA"))
else:
    y = y_raw.fillna(0).astype(int).values

# default numeric features (exclude id-like columns)
all_numeric = df.select_dtypes(include=[np.number]).columns.tolist()
# drop columns obviously not useful (id, unnamed)
exclude = [c for c in all_numeric if 'id' in c.lower() or 'unnamed' in c.lower()]
default_features = [c for c in all_numeric if c not in exclude]

st.sidebar.subheader("Modeling controls")
chosen_features = st.sidebar.multiselect("Select features (features to use for model)", default_features[:8] if len(default_features)>8 else default_features, default=default_features[:8] if len(default_features)>8 else default_features)
test_size = st.sidebar.slider("Test set size (%)", 10, 50, 20)
random_state = st.sidebar.number_input("Random state (for reproducibility)", min_value=0, max_value=9999, value=42, step=1)
model_choice = st.sidebar.selectbox("Model", ["LogisticRegression", "RandomForest", "SVM (RBF)"])
scale_data = st.sidebar.checkbox("Scale numeric features (StandardScaler)", value=True)
do_cv = st.sidebar.checkbox("Run 5-fold cross-validation", value=True)

# model hyperparams
st.sidebar.markdown("### Hyperparameters")
if model_choice == "RandomForest":
    n_estimators = st.sidebar.slider("n_estimators", 10, 500, 100, step=10)
    max_depth = st.sidebar.slider("max_depth (0 = None)", 0, 50, 0)
elif model_choice == "SVM (RBF)":
    c_val = st.sidebar.number_input("C (regularization)", 0.01, 1000.0, value=1.0, step=0.1, format="%.2f")
    gamma_val = st.sidebar.selectbox("gamma", ["scale","auto"])
else:  # Logistic
    c_val = st.sidebar.number_input("C (inverse regularization strength)", 0.01, 1000.0, value=1.0, step=0.1, format="%.2f")
    penalty = st.sidebar.selectbox("penalty", ["l2"], index=0)

# prepare X
if not chosen_features:
    st.warning("Pick at least one feature to train a model.")
    st.stop()

X = df[chosen_features].copy()
# simple missing value handling: median impute numeric cols
X = X.fillna(X.median())

# split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100.0, random_state=int(random_state), stratify=y if len(np.unique(y))>1 else None)

# build pipeline
steps = []
if scale_data:
    steps.append(("scaler", StandardScaler()))
if model_choice == "LogisticRegression":
    clf = LogisticRegression(C=float(c_val), max_iter=10000, solver="liblinear")
elif model_choice == "RandomForest":
    clf = RandomForestClassifier(n_estimators=int(n_estimators), max_depth=(None if max_depth==0 else int(max_depth)), random_state=int(random_state))
elif model_choice == "SVM (RBF)":
    clf = SVC(C=float(c_val), gamma=gamma_val, probability=True)
steps.append(("clf", clf))
pipeline = Pipeline(steps)

# Train button
if st.button("Train model"):
    with st.spinner("Training..."):
        pipeline.fit(X_train, y_train)

        # Predictions
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:,1] if hasattr(pipeline, "predict_proba") else pipeline.decision_function(X_test)
        # metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc = roc_auc_score(y_test, y_proba) if len(np.unique(y_test))>1 else float("nan")

        st.success("Training complete")
        st.subheader("Evaluation on test set")
        st.write(f"Accuracy: **{acc:.4f}** — Precision: **{prec:.4f}** — Recall: **{rec:.4f}** — F1: **{f1:.4f}** — ROC AUC: **{roc:.4f}**")

        # confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        fig_cm, ax_cm = plt.subplots(figsize=(4,3))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax_cm)
        ax_cm.set_xlabel("Predicted")
        ax_cm.set_ylabel("Actual")
        st.pyplot(fig_cm)

        # ROC curve
        if not np.isnan(roc):
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            fig_roc, ax_roc = plt.subplots(figsize=(5,4))
            ax_roc.plot(fpr, tpr, label=f"AUC = {auc(fpr,tpr):.3f}")
            ax_roc.plot([0,1],[0,1],"--", color="gray")
            ax_roc.set_xlabel("FPR")
            ax_roc.set_ylabel("TPR")
            ax_roc.set_title("ROC curve")
            ax_roc.legend()
            st.pyplot(fig_roc)

        # cross-validation scores
        if do_cv:
            cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="roc_auc" if len(np.unique(y))>1 else "accuracy")
            st.write("5-fold CV scores:", np.round(cv_scores, 4))
            st.write("CV mean:", np.round(cv_scores.mean(), 4))

        # feature importance / coefficients
        st.subheader("Feature importance / coefficients")
        try:
            # Random forest
            if model_choice == "RandomForest":
                importances = pipeline.named_steps["clf"].feature_importances_
                fi = pd.Series(importances, index=chosen_features).sort_values(ascending=False)
                st.bar_chart(fi)
                st.dataframe(fi.to_frame("importance"))
            # Logistic regression coefficients
            elif model_choice == "LogisticRegression":
                coefs = pipeline.named_steps["clf"].coef_.ravel()
                fi = pd.Series(coefs, index=chosen_features).sort_values(key=abs, ascending=False)
                st.dataframe(fi.to_frame("coef"))
            elif model_choice == "SVM (RBF)":
                st.info("SVM (RBF) does not provide simple feature importances. Consider using permutation importance or a linear kernel.")
        except Exception as e:
            st.warning(f"Could not compute feature importances: {e}")

        # save model
        model_buf = io.BytesIO()
        joblib.dump(pipeline, model_buf)
        model_buf.seek(0)
        b64 = base64.b64encode(model_buf.read()).decode()
        href = f'<a href="data:application/octet-stream;base64,{b64}" download="cancer_model.pkl">Download trained model (joblib)</a>'
        st.markdown(href, unsafe_allow_html=True)

        # keep pipeline in memory for immediate prediction below
        trained_pipeline = pipeline

# Prediction UI (single sample)
st.markdown("### Single-sample prediction")
if 'trained_pipeline' in globals():
    sample_inputs = {}
    st.write("Enter values for selected features (they will be used in same order):")
    cols1 = st.columns(2)
    for i, feat in enumerate(chosen_features):
        val = cols1[i % 2].number_input(feat, value=float(X[feat].median()))
        sample_inputs[feat] = val
    sample_df = pd.DataFrame([sample_inputs])
    if st.button("Predict single sample"):
        pred = trained_pipeline.predict(sample_df)[0]
        if isinstance(y_raw.dtype, object) or 'le_target' in globals():
            # if label encoder exists, invert
            try:
                label = le_target.inverse_transform([pred])[0]
            except Exception:
                label = str(pred)
        else:
            label = str(pred)
        proba = trained_pipeline.predict_proba(sample_df)[:,1] if hasattr(trained_pipeline, "predict_proba") else None
        st.write(f"Prediction: **{label}**")
        if proba is not None:
            st.write(f"Predicted probability (class=1): {proba[0]:.4f}")
else:
    st.info("Train a model first (press 'Train model') to enable single-sample prediction.")

# %% Phase 4 - Accuracy Test
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# Split dataset into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train a simple Logistic Regression model
model = LogisticRegression(max_iter=10000)  # Increase iterations for convergence
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

# Detailed classification report
print("\nClassification Report:\n", classification_report(y_test, y_pred))
