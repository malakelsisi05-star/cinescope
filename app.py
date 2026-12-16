import os
import pandas as pd
import streamlit as st
import utils as U

st.set_page_config(page_title="Moviescope Data Mining", layout="wide")
st.title("🎬 Moviescope – Data Mining App")

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "data", "movies_sample.csv")


@st.cache_data
def load(file):
    df = pd.read_csv(file, low_memory=False) if file is not None else pd.read_csv(DEFAULT)
    return U.prepare_movies(df)


# ---------- 1. Load data ----------
sb = st.sidebar
sb.header("1. Data")
source = sb.radio("Source", ["Default dataset", "Upload CSV"])
up = sb.file_uploader("CSV file", type="csv") if source == "Upload CSV" else None
if source == "Upload CSV" and up is None:
    st.info("Upload a CSV file or switch to the default dataset.")
    st.stop()
df = load(up)
num_cols = df.select_dtypes("number").columns.tolist()
all_cols = df.columns.tolist()
st.caption(f"{len(df):,} rows × {df.shape[1]} columns")

# ---------- 2. Method and parameters ----------
sb.header("2. Method")
task = sb.selectbox("Task", ["Outlier Detection", "Classification", "Regression", "Clustering", "Association Rules"])
default_num = [c for c in ["budget", "popularity", "vote_count", "runtime"] if c in num_cols]
default_feat = [c for c in ["budget", "popularity", "runtime", "vote_count", "release_year", "main_genre"] if c in all_cols]

if task == "Outlier Detection":
    method = sb.selectbox("Method", ["IQR", "Z-Score", "Standard Deviation"])
    cols = sb.multiselect("Numeric columns", num_cols, default=default_num)
    thr = sb.slider("Threshold", 0.5, 5.0, 1.5 if method == "IQR" else 3.0, 0.1)
    run = lambda: U.outliers(df, cols, method, thr)
elif task in ("Classification", "Regression"):
    clf = task == "Classification"
    options = all_cols if clf else num_cols
    default_t = "success" if clf else "revenue"
    target = sb.selectbox("Target", options, index=options.index(default_t) if default_t in options else 0)
    feats = sb.multiselect("Features", all_cols, default=[c for c in default_feat if c != target])
    model = sb.selectbox("Model", U.CLASSIFIERS if clf else U.REGRESSORS)
    test = sb.slider("Test size", 0.1, 0.5, 0.2, 0.05)
    param = sb.slider("Key parameter (tree depth / k neighbors / C)", 1, 30, 10)
    run = lambda: (U.classify if clf else U.regress)(df, target, feats, model, test, param)
elif task == "Clustering":
    method = sb.selectbox("Method", ["K-Means", "Hierarchical"])
    cols = sb.multiselect("Numeric columns", num_cols, default=default_num)
    k = sb.slider("Number of clusters (k)", 2, 10, 3)
    run = lambda: U.cluster(df, cols, method, k)
else:
    cols = sb.multiselect("Transaction columns", all_cols, default=["genres"] if "genres" in all_cols else [])
    sup = sb.slider("Min support", 0.005, 0.5, 0.02, 0.005)
    conf = sb.slider("Min confidence", 0.1, 1.0, 0.3, 0.05)
    run = lambda: U.rules(df, cols, sup, conf)

# ---------- 3. Run and show results ----------
if sb.button("▶ Run", type="primary"):
    try:
        with st.spinner("Running..."):
            metrics, t1, t2, f1, f2, path = run()
    except Exception as e:
        st.error(str(e))
        st.stop()
    st.subheader("Evaluation")
    st.dataframe(metrics, hide_index=True)
    c1, c2 = st.columns(2)
    c1.pyplot(f1)
    c2.pyplot(f2)
    st.subheader("Output table")
    st.dataframe(t1)
    if t2 is not None:
        st.subheader("Details (report / profile / itemsets / outlier counts)")
        st.dataframe(t2)
    with open(path, "rb") as fh:
        st.download_button("⬇ Download full results (CSV)", fh.read(), "results.csv", "text/csv")
else:
    st.info("Choose a task and parameters in the sidebar, then press **Run**.")
    st.dataframe(df.head(50))
