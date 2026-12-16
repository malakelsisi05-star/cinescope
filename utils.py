import ast, tempfile
import numpy as np, pandas as pd, joblib
from matplotlib.figure import Figure
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn import metrics as M
from mlxtend.frequent_patterns import apriori, association_rules

CLASSIFIERS = ["Random Forest", "Logistic Regression", "Decision Tree", "KNN"]
REGRESSORS = ["Random Forest", "Linear Regression", "Decision Tree", "KNN"]


def prepare_movies(df):
    """Clean a raw movies_metadata.csv (used by the GUI for uploaded files).
    Already-clean data (has 'main_genre') is returned unchanged."""
    if not {"budget", "revenue", "genres"} <= set(df.columns) or "main_genre" in df:
        return df
    df = df.copy()
    for c in ["budget", "revenue", "popularity", "runtime", "vote_average", "vote_count"]:
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["budget", "revenue", "runtime"]:
        if c in df:
            df[c] = df[c].replace(0, np.nan)
    if "runtime" in df:
        df.loc[df.runtime > 600, "runtime"] = np.nan

    def names(x):
        try:
            return "|".join(d["name"] for d in ast.literal_eval(x)) or np.nan
        except (ValueError, SyntaxError, TypeError, KeyError):
            return np.nan

    df["genres"] = df["genres"].map(names)
    df["main_genre"] = df["genres"].str.split("|").str[0].str.strip()
    if "title" in df:
        df["title"] = df["title"].str.strip()
    if "original_language" in df:
        df["original_language"] = df["original_language"].str.strip().str.lower()
    if "release_date" in df:
        d = pd.to_datetime(df["release_date"], errors="coerce")
        df["release_year"], df["release_month"] = d.dt.year, d.dt.month
    df["success"] = np.where(df.revenue > df.budget, "Hit", "Flop")
    df.loc[df.revenue.isna() | df.budget.isna(), "success"] = np.nan
    keep = ["title", "budget", "revenue", "popularity", "runtime", "vote_average", "vote_count",
            "original_language", "release_year", "release_month", "genres", "main_genre", "success"]
    return df[[c for c in keep if c in df]].drop_duplicates().reset_index(drop=True)


def _save(df):
    f = tempfile.NamedTemporaryFile(suffix=".csv", delete=False)
    df.to_csv(f.name, index=False)
    return f.name


def _fig():
    f = Figure(figsize=(6, 4), layout="constrained")
    return f, f.subplots()


def _table(d):
    return pd.DataFrame([(k, round(float(v), 4)) for k, v in d.items()], columns=["Metric", "Value"])


def _supervised(df, target, feats, name, test_size, param, clf, save=None):
    if not target or not feats:
        raise ValueError("Select a target and at least one feature.")
    feats = [c for c in feats if c != target]
    d = df.dropna(subset=[target])
    if len(d) > 15000:
        d = d.sample(15000, random_state=42)
    if len(d) < 30 or not feats:
        raise ValueError("Need at least 30 labeled rows and one feature.")
    X, y = d[feats], d[target]
    if clf:
        y = y.astype(str)
        counts = y.value_counts()
        if not 2 <= len(counts) <= 20 or counts.min() < 2:
            raise ValueError("Target needs 2-20 classes with at least 2 rows each.")
    elif not pd.api.types.is_numeric_dtype(y):
        raise ValueError("Regression target must be numeric.")
    num = X.select_dtypes("number").columns.tolist()
    cat = [c for c in feats if c not in num]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", max_categories=20, sparse_output=False)), cat)])
    p = int(param)
    if name == "KNN":
        model = (KNeighborsClassifier if clf else KNeighborsRegressor)(n_neighbors=p)
    elif name == "Decision Tree":
        model = (DecisionTreeClassifier if clf else DecisionTreeRegressor)(max_depth=p, random_state=42)
    elif name == "Random Forest":
        model = (RandomForestClassifier if clf else RandomForestRegressor)(n_estimators=100, max_depth=p, random_state=42)
    else:
        model = LogisticRegression(C=p, max_iter=2000) if clf else LinearRegression()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=42, stratify=y if clf else None)
    pipe = make_pipeline(pre, model).fit(Xtr, ytr)
    if save:
        joblib.dump(pipe, save, compress=3)
    pred = pipe.predict(Xte)
    out = Xte.assign(actual=yte, predicted=pred)
    f1, a1 = _fig()
    f2, a2 = _fig()
    return pipe, Xte, yte, pred, out, f1, a1, f2, a2


def classify(df, target, feats, name, test_size, param, save=None):
    pipe, Xte, yte, pred, out, f1, a1, f2, a2 = _supervised(df, target, feats, name, test_size, param, True, save)
    classes, proba = pipe.classes_, pipe.predict_proba(Xte)
    pr, rc, fs, _ = M.precision_recall_fscore_support(yte, pred, average="weighted", zero_division=0)
    res = {"Accuracy": M.accuracy_score(yte, pred), "Precision": pr, "Recall": rc, "F1-score": fs}
    if yte.nunique() == len(classes):
        res["ROC-AUC"] = M.roc_auc_score(yte, proba[:, 1]) if len(classes) == 2 else M.roc_auc_score(
            yte, proba, multi_class="ovr", average="weighted", labels=classes)
    M.ConfusionMatrixDisplay.from_predictions(yte, pred, ax=a1, xticks_rotation=45)
    a1.set_title("Confusion Matrix")
    for i, c in list(enumerate(classes))[1 if len(classes) == 2 else 0:]:
        if (yte == c).any():
            fpr, tpr, _ = M.roc_curve(yte == c, proba[:, i])
            a2.plot(fpr, tpr, label=str(c))
    a2.plot([0, 1], [0, 1], "k--")
    a2.set(title="ROC Curve", xlabel="False Positive Rate", ylabel="True Positive Rate")
    a2.legend(fontsize=7)
    rep = pd.DataFrame(M.classification_report(yte, pred, output_dict=True, zero_division=0)).T.round(3)
    return _table(res), out.head(100), rep.reset_index(), f1, f2, _save(out)


def regress(df, target, feats, name, test_size, param, save=None):
    *_, yte, pred, out, f1, a1, f2, a2 = _supervised(df, target, feats, name, test_size, param, False, save)
    mse = M.mean_squared_error(yte, pred)
    res = {"MAE": M.mean_absolute_error(yte, pred), "MSE": mse, "RMSE": mse ** 0.5, "R2": M.r2_score(yte, pred)}
    a1.scatter(yte, pred, s=8, alpha=.4)
    a1.plot([yte.min(), yte.max()], [yte.min(), yte.max()], "r--")
    a1.set(title="Actual vs Predicted", xlabel="Actual", ylabel="Predicted")
    a2.scatter(pred, yte - pred, s=8, alpha=.4)
    a2.axhline(0, color="r")
    a2.set(title="Residuals", xlabel="Predicted", ylabel="Residual")
    return _table(res), out.head(100), None, f1, f2, _save(out)


def cluster(df, cols, method, k):
    if not cols or len(cols) < 2:
        raise ValueError("Select at least 2 numerical columns.")
    d = df.dropna(subset=cols)
    k = int(k)
    if len(d) > 5000:
        d = d.sample(5000, random_state=42)
    if len(d) <= k:
        raise ValueError("Not enough complete rows.")
    X = StandardScaler().fit_transform(d[cols])
    model = KMeans(k, n_init=10, random_state=42) if method == "K-Means" else AgglomerativeClustering(k)
    lab = model.fit_predict(X)
    sse = sum(((X[lab == i] - X[lab == i].mean(0)) ** 2).sum() for i in np.unique(lab))
    res = {"Silhouette": M.silhouette_score(X, lab), "SSE / WCSS": sse, "Rows used": len(d)}
    xy = PCA(2).fit_transform(X)
    f1, a1 = _fig()
    f2, a2 = _fig()
    a1.scatter(xy[:, 0], xy[:, 1], c=lab, s=8, cmap="tab10")
    a1.set(title="PCA Projection", xlabel="PC1", ylabel="PC2")
    sizes = pd.Series(lab).value_counts().sort_index()
    a2.bar(sizes.index.astype(str), sizes.values)
    a2.set(title="Cluster Distribution", xlabel="Cluster", ylabel="Rows")
    out = d.assign(cluster=lab)
    profile = out.groupby("cluster")[cols].mean().round(2)
    profile["count"] = sizes
    return _table(res), out.head(100), profile.reset_index(), f1, f2, _save(out)


def rules(df, cols, support, confidence):
    if not cols:
        raise ValueError("Select at least one transaction column.")
    d = df[cols].copy()
    for c in cols:
        if pd.api.types.is_numeric_dtype(d[c]) and d[c].nunique() > 10:
            d[c] = pd.qcut(d[c], 3, duplicates="drop").astype(str).where(d[c].notna())
    baskets = [{f"{c}={v}" for c, x in zip(cols, row) if pd.notna(x) for v in str(x).split("|")}
               for row in d.itertuples(index=False)]
    baskets = [b for b in baskets if b]
    if len(baskets) < 10:
        raise ValueError("Need at least 10 transactions.")
    freq = pd.Series([i for b in baskets for i in b]).value_counts() / len(baskets)
    items = freq[freq >= support].head(150).index
    if not len(items):
        raise ValueError("No frequent items. Lower the minimum support.")
    onehot = pd.DataFrame([[i in b for i in items] for b in baskets], columns=items)
    sets = apriori(onehot, min_support=support, use_colnames=True, max_len=3)
    r = association_rules(sets, metric="confidence", min_threshold=confidence)
    if r.empty:
        raise ValueError("No rules found. Lower support or confidence.")
    r = r.sort_values(["lift", "confidence"], ascending=False)
    for c in ["antecedents", "consequents"]:
        r[c] = r[c].map(lambda s: ", ".join(sorted(s)))
    r = r[["antecedents", "consequents", "support", "confidence", "lift"]].round(4)
    sets["itemsets"] = sets.itemsets.map(lambda s: ", ".join(sorted(s)))
    sets = sets.sort_values("support", ascending=False).round(4)
    f1, a1 = _fig()
    f2, a2 = _fig()
    a1.scatter(r.support, r.confidence, c=r.lift, s=15)
    a1.set(title="Support vs Confidence (color = Lift)", xlabel="Support", ylabel="Confidence")
    top = r.head(10)
    a2.barh([f"{a} > {b}"[:45] for a, b in zip(top.antecedents, top.consequents)], top.lift)
    a2.invert_yaxis()
    a2.tick_params(labelsize=7)
    a2.set_title("Top 10 Rules by Lift")
    res = {"Transactions": len(baskets), "Itemsets": len(sets), "Rules": len(r)}
    return _table(res), top, sets.head(100), f1, f2, _save(r)


def outlier_score(df, cols, method):
    """Row-level anomaly score = max over columns of the per-column score."""
    X = df[cols]
    if method == "IQR":
        q1, q3 = X.quantile(.25), X.quantile(.75)
        iqr = (q3 - q1).replace(0, np.nan)
        s = pd.concat([(q1 - X) / iqr, (X - q3) / iqr]).groupby(level=0).max().clip(lower=0)
    elif method == "Z-Score":
        s = ((X - X.mean()) / X.std(ddof=0).replace(0, np.nan)).abs()
    else:  # Standard Deviation method: distance from the mean in std units
        s = (X - X.mean()).abs() / X.std().replace(0, np.nan)
    return s.max(axis=1).fillna(0)


def outliers(df, cols, method, threshold):
    if not cols:
        raise ValueError("Select at least one numerical column.")
    X = df[cols]
    if X.count().min() < 5:
        raise ValueError("Each column needs at least 5 values.")
    if method == "IQR":
        q1, q3 = X.quantile(.25), X.quantile(.75)
        iqr = (q3 - q1).replace(0, np.nan)
        score = pd.concat([(q1 - X) / iqr, (X - q3) / iqr]).groupby(level=0).max().clip(lower=0)
        mask = score > threshold
    elif method == "Z-Score":
        score = ((X - X.mean()) / X.std(ddof=0).replace(0, np.nan)).abs()
        mask = score > threshold
    else:
        mean, std = X.mean(), X.std()
        mask = (X < mean - threshold * std) | (X > mean + threshold * std)
        score = (X - mean).abs() / std.replace(0, np.nan)
    rows = mask.any(axis=1)
    out = df[rows]
    counts = pd.DataFrame({"column": cols, "outliers": mask.sum().values,
                           "percent": (100 * mask.sum() / X.count()).round(2).values})
    res = {"Outlier rows": rows.sum(), "Percent of rows": 100 * rows.mean()}
    f1 = Figure(figsize=(6, 4), layout="constrained")
    f2 = Figure(figsize=(6, 4), layout="constrained")
    for f, data, title in [(f1, X, "Boxplot"), (f2, score, "Score distribution")]:
        for ax, c in zip(np.atleast_1d(f.subplots(1, len(cols[:4]))), cols[:4]):
            v = data[c].dropna()
            if title == "Boxplot":
                ax.boxplot(v)
            else:
                ax.hist(v, bins=30)
                ax.axvline(threshold, color="r", ls="--")
            ax.set_title(c, fontsize=9)
        f.suptitle(title)
    return _table(res), out.head(100), counts, f1, f2, _save(out)
