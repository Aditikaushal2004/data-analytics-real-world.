"""Data Analytics Using Real-World Datasets - interactive analytics + data mining app.

Run with:  streamlit run app.py
"""
import csv
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import livedata as live
import mining as m
import report as rpt
import textmining as tm

DATA_DIR = Path(__file__).parent / "data"

DATASETS = {
    "Telco Customer Churn": dict(
        file="telco.csv", target="Churn",
        about="7,043 telecom customers. Question: who is likely to leave (churn)?"),
    "Titanic Passengers": dict(
        file="titanic.csv", target="survived",
        about="891 passengers. Question: who survived and why?"),
    "Palmer Penguins": dict(
        file="penguins.csv", target="species",
        about="344 penguins measured in Antarctica. Good for clustering and species prediction."),
    "Restaurant Tips": dict(
        file="tips.csv", target="smoker",
        about="244 restaurant bills with tip, day, time and party size."),
    "Diamonds": dict(
        file="diamonds.csv", target="cut",
        about="53,940 diamonds with price, carat and quality. A big dataset to try."),
}

st.set_page_config(page_title="Data Analytics Using Real-World Datasets",
                   page_icon="📊", layout="wide")


# ------------------------------------------------------------------ helpers
@st.cache_data(show_spinner=False)
def load_builtin(file: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / file)


@st.cache_data(show_spinner=False)
def load_groceries() -> list:
    with open(DATA_DIR / "groceries.csv", newline="") as f:
        return [[i.strip() for i in r if i.strip()] for r in csv.reader(f)]


def need_data():
    if "df" not in st.session_state:
        st.info("Please load a dataset first on the **1. Load data** page.")
        st.stop()
    return st.session_state["df"]


def numeric_cols(df):
    return df.select_dtypes(include="number").columns.tolist()


def cat_cols(df):
    return [c for c in df.columns if c not in numeric_cols(df)]


# ------------------------------------------------------------------ sidebar
st.sidebar.title("📊 Data Analytics")
st.sidebar.caption("Real-world datasets + data mining")
PAGES = ["1. Load data", "2. Clean data", "3. Explore (EDA)", "4. Clustering",
         "5. Prediction (classification)", "6. Association rules",
         "7. Text mining", "8. Live data (internet)", "9. PDF report"]
page = st.sidebar.radio("Steps", PAGES)
if "name" in st.session_state:
    st.sidebar.success(f"Dataset: {st.session_state['name']}\n\n"
                       f"{len(st.session_state['df']):,} rows × {st.session_state['df'].shape[1]} columns")

# ------------------------------------------------------------------ 1. load
if page == PAGES[0]:
    st.title("Data Analytics Using Real-World Datasets")
    st.write("Pick a real dataset (or upload your own CSV), clean it, explore it, "
             "then run data mining: clustering, prediction, association rules and text mining.")
    src = st.radio("Where is your data?", ["Built-in real datasets", "Upload my own CSV"],
                   horizontal=True)
    if src == "Built-in real datasets":
        name = st.selectbox("Dataset", list(DATASETS))
        st.caption(DATASETS[name]["about"])
        if st.button("Load this dataset", type="primary"):
            df = load_builtin(DATASETS[name]["file"])
            df, fixed = m.fix_numeric_text(df)
            st.session_state.update(raw=df, df=df, name=name,
                                    target=DATASETS[name]["target"])
            for k in ("clean_log", "clustered", "cluster_profile", "clf", "rules"):
                st.session_state.pop(k, None)
            if fixed:
                st.toast(f"Converted text to numbers in: {', '.join(fixed)}")
    else:
        up = st.file_uploader("CSV file", type="csv")
        if up is not None:
            df = pd.read_csv(up)
            df, _ = m.fix_numeric_text(df)
            st.session_state.update(raw=df, df=df, name=up.name, target=None)

    if "df" in st.session_state:
        df = st.session_state["df"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", f"{len(df):,}")
        c2.metric("Columns", df.shape[1])
        c3.metric("Numeric columns", len(numeric_cols(df)))
        c4.metric("Missing values", f"{int(df.isna().sum().sum()):,}")
        st.subheader("Preview")
        st.dataframe(df.head(100), width="stretch")
        st.subheader("Column summary")
        st.dataframe(df.describe(include="all").T, width="stretch")

# ------------------------------------------------------------------ 2. clean
elif page == PAGES[1]:
    st.title("Clean data")
    df = need_data()
    raw = st.session_state["raw"]
    rep = m.missing_report(raw)
    st.subheader("Problems found in the original data")
    c1, c2 = st.columns(2)
    c1.metric("Duplicate rows", int(raw.duplicated().sum()))
    c2.metric("Columns with missing values", len(rep))
    if len(rep):
        st.dataframe(rep, width="stretch")
    else:
        st.success("No missing values.")
    st.subheader("Choose how to fix them")
    a, b, c, d = st.columns(4)
    ns = a.selectbox("Missing numbers", ["median", "mean", "drop rows", "leave"])
    cs = b.selectbox("Missing text", ["mode", "drop rows", "leave"])
    dd = c.checkbox("Remove duplicates", True)
    oc = d.checkbox("Cap outliers (IQR rule)", False)
    if st.button("Apply cleaning", type="primary"):
        cleaned, log = m.clean(raw, ns, cs, dd, oc)
        st.session_state["df"] = cleaned
        st.session_state["clean_log"] = log
        st.success(f"Done. {len(raw):,} rows → {len(cleaned):,} rows.")
        st.json(log)
    if st.session_state["df"] is not raw:
        st.caption("The cleaned data is now used by all the next pages.")

# ------------------------------------------------------------------ 3. EDA
elif page == PAGES[2]:
    st.title("Explore the data")
    df = need_data()
    nums, cats = numeric_cols(df), cat_cols(df)
    t1, t2, t3, t4 = st.tabs(["Distributions", "Relationships", "Correlations", "Group summary"])
    with t1:
        col = st.selectbox("Column", m.drop_id_like(df, list(df.columns)))
        if col in nums:
            st.plotly_chart(px.histogram(df, x=col, nbins=40, marginal="box"),
                            width="stretch")
        else:
            vc = df[col].value_counts().head(25).reset_index()
            vc.columns = [col, "count"]
            st.plotly_chart(px.bar(vc, x=col, y="count"), width="stretch")
    with t2:
        if len(nums) >= 2:
            x = st.selectbox("X", nums, index=0)
            y = st.selectbox("Y", nums, index=1)
            color = st.selectbox("Colour by", ["(none)"] + [c for c in cats if df[c].nunique() <= 12])
            data = df.sample(min(len(df), 5000), random_state=1)
            st.plotly_chart(px.scatter(data, x=x, y=y,
                                       color=None if color == "(none)" else color,
                                       opacity=0.6, trendline=None), width="stretch")
        else:
            st.info("Need at least two numeric columns.")
    with t3:
        if len(nums) >= 2:
            corr = df[nums].corr().round(2)
            st.plotly_chart(px.imshow(corr, text_auto=True, color_continuous_scale="RdBu_r",
                                      zmin=-1, zmax=1, aspect="auto"), width="stretch")
            st.caption("Close to +1: both go up together. Close to -1: one goes up, the other goes down.")
        else:
            st.info("Need at least two numeric columns.")
    with t4:
        small = [c for c in cats if df[c].nunique() <= 20]
        if not small:
            st.info("Need a text column with few groups.")
        else:
            g = st.selectbox("Group by", small)
            kinds = (["Average of a number"] if nums else []) + \
                    (["Percent of a category"] if len(small) > 1 else [])
            mode = st.radio("Show", kinds, horizontal=True)
            if mode.startswith("Average"):
                v = st.selectbox("Average of", nums)
                res = df.groupby(g)[v].agg(["count", "mean", "median"]).round(2).reset_index()
                st.dataframe(res, width="stretch")
                st.plotly_chart(px.bar(res, x=g, y="mean"), width="stretch")
            else:
                others = [c for c in small if c != g]
                dflt = st.session_state.get("target")
                tgt = st.selectbox("Category column", others,
                                   index=others.index(dflt) if dflt in others else 0)
                val = st.selectbox("Which value?", sorted(df[tgt].dropna().astype(str).unique()))
                col_name = f"% with {tgt} = {val}"
                res = (df.groupby(g)[tgt].agg(lambda x: (x.astype(str) == val).mean() * 100)
                       .round(1).rename(col_name).reset_index())
                res.insert(1, "count", df.groupby(g).size().values)
                st.dataframe(res, width="stretch")
                st.plotly_chart(px.bar(res, x=g, y=col_name), width="stretch")
                st.caption("Example: group by Contract and look at Churn = Yes to see which "
                           "contract types lose the most customers.")

# ------------------------------------------------------------------ 4. clustering
elif page == PAGES[3]:
    st.title("Clustering (find hidden groups)")
    st.write("K-Means puts similar rows in the same group without being told the answer. "
             "Example: grouping customers by how long they stay and how much they pay.")
    df = need_data()
    nums = numeric_cols(df)
    if len(nums) < 2:
        st.warning("Need at least two numeric columns.")
        st.stop()
    real = [c for c in nums if df[c].nunique() > 10] or nums  # skip 0/1 flags by default
    cols = st.multiselect("Columns to group by", nums, default=real[:4])
    st.caption("Tip: yes/no columns like SeniorCitizen split the groups by themselves, so they are left out by default.")
    if len(cols) < 2:
        st.stop()
    X = m.prepare_numeric(df, cols)
    with st.spinner("Trying different numbers of groups..."):
        scan = m.kmeans_scan(X, 2, 8)
    best = int(scan.loc[scan["silhouette"].idxmax(), "k"])
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.line(scan, x="k", y="inertia", markers=True, title="Elbow chart"),
                    width="stretch")
    c2.plotly_chart(px.line(scan, x="k", y="silhouette", markers=True,
                            title="Silhouette score (higher is better)"), width="stretch")
    st.caption(f"Suggested number of groups: **{best}** (best silhouette score).")
    k = st.slider("Number of groups (k)", 2, 8, best)
    res, profile = m.run_kmeans(df, cols, k)
    st.session_state["clustered"] = res
    st.session_state["cluster_profile"] = profile
    st.subheader("Groups on a 2D map (PCA)")
    st.plotly_chart(px.scatter(res.sample(min(len(res), 5000), random_state=1), x="pc1", y="pc2",
                               color="cluster", opacity=0.6), width="stretch")
    st.subheader("What each group looks like (average values)")
    st.dataframe(profile, width="stretch")

# ------------------------------------------------------------------ 5. classification
elif page == PAGES[4]:
    st.title("Prediction (classification)")
    st.write("Teach a model using past rows, then test it on rows it has never seen.")
    df = need_data()
    default_t = st.session_state.get("target")
    options = [c for c in df.columns if 2 <= df[c].nunique() <= 10]
    if not options:
        st.warning("No suitable target column (needs 2 to 10 different values).")
        st.stop()
    idx = options.index(default_t) if default_t in options else 0
    target = st.selectbox("What do you want to predict?", options, index=idx)
    feats_all = m.drop_id_like(df, [c for c in df.columns if c != target])
    feats = st.multiselect("Columns used to predict", feats_all, default=feats_all)
    mname = st.selectbox("Model", list(m.MODELS))
    ts = st.slider("Share of data kept for testing", 0.1, 0.5, 0.25, 0.05)
    if feats and st.button("Train model", type="primary"):
        with st.spinner("Training..."):
            st.session_state["clf"] = m.train_classifier(df, target, feats, mname, ts)
            st.session_state["clf_target"] = target
    r = st.session_state.get("clf")
    if r and st.session_state.get("clf_target") == target:
        c = st.columns(5)
        c[0].metric("Accuracy", f"{r['accuracy']:.1%}")
        c[1].metric("Precision", f"{r['precision']:.1%}")
        c[2].metric("Recall", f"{r['recall']:.1%}")
        c[3].metric("F1 score", f"{r['f1']:.1%}")
        if "auc" in r:
            c[4].metric("AUC", f"{r['auc']:.3f}")
        st.caption(f"A model that always guesses the most common answer scores {r['baseline']:.1%}. "
                   f"Trained on {r['n_train']:,} rows, tested on {r['n_test']:,} rows."
                   + (f" 5-fold cross-check accuracy: {r['cv'].mean():.1%}." if r["cv"] is not None else ""))
        a, b = st.columns(2)
        a.subheader("Confusion matrix")
        a.plotly_chart(px.imshow(r["confusion"], text_auto=True, color_continuous_scale="Blues"),
                       width="stretch")
        b.subheader("Most important columns")
        imp = r["importance"].sort_values("importance")
        b.plotly_chart(px.bar(imp, x="importance", y="feature", orientation="h"),
                       width="stretch")
        if "roc" in r:
            fig = px.line(r["roc"], x="False positive rate", y="True positive rate",
                          title=f"ROC curve (AUC {r['auc']:.3f})")
            fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(dash="dash"))
            st.plotly_chart(fig, width="stretch")

        st.subheader("Try it: predict for a new row")
        with st.form("predict"):
            vals = {}
            cols = st.columns(3)
            for i, f in enumerate(r["features"]):
                box = cols[i % 3]
                if pd.api.types.is_numeric_dtype(df[f]):
                    vals[f] = box.number_input(f, value=float(df[f].median()))
                else:
                    opts = sorted(df[f].dropna().astype(str).unique())
                    mode = df[f].mode().iloc[0]
                    vals[f] = box.selectbox(f, opts, index=opts.index(str(mode)))
            go = st.form_submit_button("Predict")
        if go:
            row = pd.DataFrame([vals])
            proba = r["pipeline"].predict_proba(row)[0]
            pred = r["classes"][int(proba.argmax())]
            st.success(f"Prediction: **{pred}** ({proba.max():.1%} sure)")
            st.dataframe(pd.DataFrame({"class": r["classes"], "probability": proba.round(3)}),
                         hide_index=True)

# ------------------------------------------------------------------ 6. association
elif page == PAGES[5]:
    st.title("Association rules (what goes together)")
    st.write("Finds rules like *people who buy A and B also buy C*. This is the classic "
             "market-basket analysis (Apriori algorithm).")
    src = st.radio("Source", ["Groceries shopping baskets (9,835 real baskets)",
                              "Upload a basket CSV (one basket per row)",
                              "Use text columns of the loaded dataset"])
    tx = None
    if src.startswith("Groceries"):
        tx = load_groceries()
    elif src.startswith("Upload"):
        up = st.file_uploader("Basket CSV, no header, items separated by commas", type="csv")
        if up:
            tx = [[i.strip() for i in r if i.strip()] for r in csv.reader(up.read().decode().splitlines())]
    else:
        df = need_data()
        small = [c for c in cat_cols(df) if df[c].nunique() <= 15]
        pick = st.multiselect("Columns", small, default=small[:8])
        if pick:
            tx = [[f"{c}={v}" for c, v in zip(pick, row) if pd.notna(v)]
                  for row in df[pick].itertuples(index=False)]
    if tx:
        c1, c2, c3 = st.columns(3)
        sup = c1.slider("Minimum support (how common)", 0.005, 0.3, 0.01, 0.005)
        conf = c2.slider("Minimum confidence (how reliable)", 0.05, 1.0, 0.2, 0.05)
        lift = c3.slider("Minimum lift (1 = no link)", 1.0, 5.0, 1.0, 0.1)
        with st.spinner("Mining rules..."):
            freq, rules = m.mine_rules(tx, sup, conf, lift)
        st.metric("Baskets", f"{len(tx):,}")
        if rules.empty:
            st.warning("No rules found. Try lowering support or confidence.")
        else:
            st.session_state["rules"] = rules
            st.write(f"**{len(freq)}** common item sets, **{len(rules)}** rules.")
            st.dataframe(rules.head(200), width="stretch")
            st.plotly_chart(px.scatter(rules, x="support", y="confidence", color="lift",
                                       hover_data=["antecedents", "consequents"],
                                       title="Each dot is a rule"), width="stretch")
            st.caption("Lift above 1 means the items are bought together more than by chance.")

# ------------------------------------------------------------------ 7. text mining
elif page == PAGES[6]:
    st.title("Text mining (learn from words)")
    st.write("Turns text into numbers (TF-IDF), then learns which words point to which label, "
             "for example spam or not spam, positive or negative review.")
    src = st.radio("Text data", ["Built-in", "Upload my CSV"], horizontal=True)
    tdf = None
    if src == "Built-in":
        tname = st.selectbox("Dataset", list(tm.TEXT_SETS))
        tdf = tm.load_text_set(tname)
    else:
        up = st.file_uploader("CSV with a text column and a label column", type="csv", key="textup")
        if up:
            raw_t = pd.read_csv(up)
            a, b = st.columns(2)
            tcol = a.selectbox("Text column", raw_t.columns)
            lcol = b.selectbox("Label column", [c for c in raw_t.columns if c != tcol])
            tdf = raw_t[[tcol, lcol]].dropna().rename(columns={tcol: "text", lcol: "label"})
    if tdf is not None:
        st.caption(f"{len(tdf):,} texts. Labels: " + ", ".join(f"{k} ({v:,})" for k, v in tdf["label"].value_counts().items()))
        t1, t2, t3 = st.tabs(["Common words", "Train a model", "Try your own text"])
        with t1:
            lab = st.selectbox("Show words for", ["all"] + sorted(tdf["label"].astype(str).unique()))
            sub = tdf if lab == "all" else tdf[tdf["label"].astype(str) == lab]
            wc = tm.word_counts(sub["text"], 20)
            st.plotly_chart(px.bar(wc.sort_values("count"), x="count", y="word", orientation="h"),
                            width="stretch")
        with t2:
            mdl = st.selectbox("Model", ["Logistic Regression", "Naive Bayes"])
            if st.button("Train text model", type="primary"):
                with st.spinner("Training..."):
                    st.session_state["text"] = tm.train_text_model(tdf["text"], tdf["label"], mdl)
            r = st.session_state.get("text")
            if r:
                c = st.columns(4)
                c[0].metric("Accuracy", f"{r['accuracy']:.1%}")
                c[1].metric("Precision", f"{r['precision']:.1%}")
                c[2].metric("Recall", f"{r['recall']:.1%}")
                c[3].metric("F1 score", f"{r['f1']:.1%}")
                st.caption(f"Always guessing the most common label scores {r['baseline']:.1%}.")
                a, b = st.columns(2)
                a.subheader("Confusion matrix")
                a.plotly_chart(px.imshow(r["confusion"], text_auto=True, color_continuous_scale="Blues"),
                               width="stretch")
                b.subheader("Words that point to each label")
                for cl, words in r["top_words"].items():
                    b.markdown(f"**{cl}:** " + ", ".join(words[:12]))
        with t3:
            r = st.session_state.get("text")
            if not r:
                st.info("Train a model in the previous tab first.")
            else:
                txt = st.text_area("Type or paste a message")
                if txt.strip():
                    proba = r["pipeline"].predict_proba([txt])[0]
                    st.success(f"Prediction: **{r['classes'][int(proba.argmax())]}** ({proba.max():.1%} sure)")

# ------------------------------------------------------------------ 10. live data
elif page == PAGES[7]:
    import datetime as dt
    st.title("Live data from the internet")
    st.write("Download fresh data from free public services (no account needed). "
             "Needs an internet connection. After loading, use any other page on it.")
    t1, t2 = st.tabs(["Weather history (Open-Meteo)", "Country statistics (World Bank)"])
    with t1:
        city = st.selectbox("City", list(live.CITIES))
        end_d = dt.date.today() - dt.timedelta(days=7)
        picked = st.date_input("Dates", (end_d - dt.timedelta(days=730), end_d))
        if len(picked) != 2:
            st.info("Pick both a start and an end date.")
            st.stop()
        start_d, end_d = picked
        if st.button("Fetch weather", type="primary"):
            try:
                with st.spinner("Downloading..."):
                    st.session_state["live"] = (f"Weather {city}", live.fetch_weather(city, start_d, end_d))
            except live.LiveDataError as e:
                st.error(str(e))
    with t2:
        inds = st.multiselect("Indicators", list(live.WB_INDICATORS), default=list(live.WB_INDICATORS)[:4])
        y1, y2 = st.slider("Years", 1990, 2023, (2000, 2022))
        if inds and st.button("Fetch country data", type="primary"):
            try:
                with st.spinner("Downloading..."):
                    st.session_state["live"] = ("World Bank countries", live.fetch_worldbank(inds, y1, y2))
            except live.LiveDataError as e:
                st.error(str(e))
    if "live" in st.session_state:
        lname, ldf = st.session_state["live"]
        st.subheader(f"{lname}: {len(ldf):,} rows")
        if "date" in ldf.columns:
            tcols = [c for c in ("temp_max_C", "temp_min_C") if c in ldf.columns]
            st.plotly_chart(px.line(ldf, x="date", y=tcols, title="Daily temperature (°C)"),
                            width="stretch")
        elif {"country", "year"} <= set(ldf.columns):
            inds = [c for c in ldf.columns if c not in ("country", "year")]
            a, b = st.columns(2)
            ind = a.selectbox("Indicator to chart", inds)
            ctry = sorted(ldf["country"].unique())
            pick = b.multiselect("Countries", ctry, default=ctry[:5])
            st.plotly_chart(px.line(ldf[ldf["country"].isin(pick)], x="year", y=ind, color="country"),
                            width="stretch")
        st.dataframe(ldf.head(200), width="stretch")
        if st.button("Use this data in the other pages"):
            ldf2, _ = m.fix_numeric_text(ldf)
            st.session_state.update(raw=ldf2, df=ldf2, name=lname, target=None)
            for k in ("clean_log", "clustered", "cluster_profile", "clf", "rules"):
                st.session_state.pop(k, None)
            st.success("Loaded. Open Clean, Explore or Clustering from the left menu.")

# ------------------------------------------------------------------ 11. pdf report
elif page == PAGES[8]:
    st.title("PDF report")
    st.write("Builds a PDF from everything you have run so far in this session.")
    ss = st.session_state
    parts = {"Data overview": "df" in ss, "Prediction": "clf" in ss, "Clustering": "cluster_profile" in ss,
             "Association rules": "rules" in ss,
             "Text mining": "text" in ss}
    for k, v in parts.items():
        st.write(("✅ " if v else "⬜ ") + k)
    st.caption("Run more pages first to fill more sections.")
    if "df" in ss and st.button("Create PDF", type="primary"):
        data = {k: ss.get(k) for k in ("name", "df", "clean_log", "clf", "clf_target", "clustered",
                                       "cluster_profile", "rules", "text")}
        st.session_state["pdf"] = rpt.build_pdf(data)
    if "pdf" in ss:
        st.download_button("Download PDF", ss["pdf"], "analytics_report.pdf", "application/pdf")
