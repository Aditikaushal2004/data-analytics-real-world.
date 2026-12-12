"""Core data cleaning and data mining functions (no UI code here, so they can be tested)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve, silhouette_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------- cleaning
def fix_numeric_text(df: pd.DataFrame, threshold: float = 0.9) -> tuple[pd.DataFrame, list]:
    """Turn text columns that are really numbers (e.g. ' 12.5 ') into numeric columns."""
    df = df.copy()
    changed = []
    for col in df.columns:
        if not (pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col])):
            s = df[col].astype("string").str.strip()
            s = s.replace("", pd.NA)
            conv = pd.to_numeric(s, errors="coerce")
            if s.notna().sum() > 0 and conv.notna().sum() / s.notna().sum() >= threshold:
                df[col] = conv
                changed.append(col)
    return df, changed


def missing_report(df: pd.DataFrame) -> pd.DataFrame:
    rep = pd.DataFrame({
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(2),
        "unique": df.nunique(),
        "type": df.dtypes.astype(str),
    })
    return rep[rep["missing"] > 0].sort_values("missing", ascending=False)


def clean(df: pd.DataFrame, num_strategy="median", cat_strategy="mode",
          drop_duplicates=True, cap_outliers=False) -> tuple[pd.DataFrame, dict]:
    """Return cleaned copy and a log of what was done."""
    log = {}
    out = df.copy()
    if drop_duplicates:
        n = out.duplicated().sum()
        out = out.drop_duplicates()
        log["duplicates_removed"] = int(n)
    num = out.select_dtypes(include="number").columns
    cat = [c for c in out.columns if c not in num]
    filled = 0
    if num_strategy == "drop rows" or cat_strategy == "drop rows":
        before = len(out)
        subset = (list(num) if num_strategy == "drop rows" else []) + \
                 (cat if cat_strategy == "drop rows" else [])
        out = out.dropna(subset=subset)
        log["rows_dropped_for_missing"] = before - len(out)
    for c in num:
        if out[c].isna().any() and num_strategy in ("median", "mean"):
            filled += int(out[c].isna().sum())
            out[c] = out[c].fillna(out[c].median() if num_strategy == "median" else out[c].mean())
    for c in cat:
        if out[c].isna().any() and cat_strategy == "mode":
            filled += int(out[c].isna().sum())
            mode = out[c].mode(dropna=True)
            out[c] = out[c].fillna(mode.iloc[0] if len(mode) else "Unknown")
    log["values_filled"] = filled
    if cap_outliers:
        capped = 0
        for c in num:
            if out[c].nunique() <= 10:  # 0/1 flags and small codes are not real measurements
                continue
            q1, q3 = out[c].quantile([0.25, 0.75])
            iqr = q3 - q1
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            capped += int(((out[c] < lo) | (out[c] > hi)).sum())
            out[c] = out[c].clip(lo, hi)
        log["outlier_values_capped"] = capped
    return out.reset_index(drop=True), log


# ---------------------------------------------------------------- clustering
def prepare_numeric(df: pd.DataFrame, cols: list) -> np.ndarray:
    X = df[cols].copy()
    X = X.fillna(X.median())
    return StandardScaler().fit_transform(X)


def kmeans_scan(X: np.ndarray, k_min=2, k_max=8, seed=42) -> pd.DataFrame:
    rows = []
    sample = X if len(X) <= 5000 else X[np.random.RandomState(seed).choice(len(X), 5000, replace=False)]
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        labels_s = km.predict(sample)
        rows.append({"k": k, "inertia": km.inertia_,
                     "silhouette": silhouette_score(sample, labels_s)})
    return pd.DataFrame(rows)


def run_kmeans(df: pd.DataFrame, cols: list, k: int, seed=42):
    X = prepare_numeric(df, cols)
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    coords = PCA(n_components=2, random_state=seed).fit_transform(X)
    res = df.copy()
    res["cluster"] = km.labels_.astype(str)
    res["pc1"], res["pc2"] = coords[:, 0], coords[:, 1]
    profile = res.groupby("cluster")[cols].mean().round(2)
    profile.insert(0, "size", res["cluster"].value_counts().sort_index())
    return res, profile


# ---------------------------------------------------------------- classification
MODELS = {
    "Logistic Regression": lambda: LogisticRegression(max_iter=1000),
    "Decision Tree": lambda: DecisionTreeClassifier(max_depth=6, random_state=42),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=42),
}


def drop_id_like(df: pd.DataFrame, cols: list) -> list:
    """Remove columns that look like unique IDs (every value different)."""
    keep = []
    for c in cols:
        if not pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 0.9 * len(df):
            continue
        keep.append(c)
    return keep


def build_pipeline(df: pd.DataFrame, features: list, model_name: str) -> Pipeline:
    num = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in features if c not in num]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])
    return Pipeline([("pre", pre), ("model", MODELS[model_name]())])


def train_classifier(df: pd.DataFrame, target: str, features: list, model_name: str,
                     test_size=0.25, seed=42) -> dict:
    data = df.dropna(subset=[target])
    y = data[target].astype(str)
    X = data[features]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed,
                                          stratify=y if y.value_counts().min() >= 2 else None)
    pipe = build_pipeline(data, features, model_name).fit(Xtr, ytr)
    pred = pipe.predict(Xte)
    classes = list(pipe.classes_)
    avg = "binary" if len(classes) == 2 else "weighted"
    kw = {"pos_label": classes[1]} if len(classes) == 2 else {}
    out = {
        "pipeline": pipe, "classes": classes, "features": features,
        "accuracy": accuracy_score(yte, pred),
        "precision": precision_score(yte, pred, average=avg, zero_division=0, **kw),
        "recall": recall_score(yte, pred, average=avg, zero_division=0, **kw),
        "f1": f1_score(yte, pred, average=avg, zero_division=0, **kw),
        "confusion": pd.DataFrame(confusion_matrix(yte, pred, labels=classes),
                                  index=[f"actual {c}" for c in classes],
                                  columns=[f"predicted {c}" for c in classes]),
        "baseline": float(yte.value_counts(normalize=True).max()),
        "n_train": len(Xtr), "n_test": len(Xte),
    }
    if len(classes) == 2:
        proba = pipe.predict_proba(Xte)[:, 1]
        out["auc"] = roc_auc_score(yte, proba)
        fpr, tpr, _ = roc_curve(yte, proba, pos_label=classes[1])
        out["roc"] = pd.DataFrame({"False positive rate": fpr, "True positive rate": tpr})
    try:
        out["cv"] = cross_val_score(build_pipeline(data, features, model_name), X, y,
                                    cv=5, scoring="accuracy", n_jobs=1)
    except Exception:
        out["cv"] = None
    model = pipe.named_steps["model"]
    names = pipe.named_steps["pre"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
    else:
        coef = model.coef_
        imp = np.abs(coef).mean(axis=0)
    out["importance"] = (pd.DataFrame({"feature": names, "importance": imp})
                         .sort_values("importance", ascending=False).head(15))
    return out


# ---------------------------------------------------------------- association rules
def load_transactions(df: pd.DataFrame) -> list:
    """Each row = one basket; items are the non-empty cells (comma-separated file)."""
    return [[str(v).strip() for v in row if pd.notna(v) and str(v).strip()]
            for row in df.itertuples(index=False)]


def mine_rules(transactions: list, min_support=0.01, min_conf=0.2, min_lift=1.0):
    from mlxtend.frequent_patterns import apriori, association_rules
    from mlxtend.preprocessing import TransactionEncoder
    te = TransactionEncoder()
    arr = te.fit(transactions).transform(transactions, sparse=True)
    onehot = pd.DataFrame.sparse.from_spmatrix(arr, columns=te.columns_).astype(bool)
    freq = apriori(onehot, min_support=min_support, use_colnames=True)
    if freq.empty:
        return freq, pd.DataFrame()
    rules = association_rules(freq, metric="confidence", min_threshold=min_conf)
    rules = rules[rules["lift"] >= min_lift].copy()
    for c in ("antecedents", "consequents"):
        rules[c] = rules[c].apply(lambda s: ", ".join(sorted(s)))
    rules = rules[["antecedents", "consequents", "support", "confidence", "lift"]]
    rules = rules.sort_values("lift", ascending=False).reset_index(drop=True).round(4)
    return freq, rules
