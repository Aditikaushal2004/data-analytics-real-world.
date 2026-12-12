"""Build a PDF report from the results stored in the app."""
import io
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from fpdf import FPDF  # noqa: E402


def _t(s) -> str:
    """fpdf core fonts only know Latin-1; replace anything else."""
    return str(s).encode("latin-1", "replace").decode("latin-1")


class _PDF(FPDF):
    def header(self):
        self.set_font("Helvetica", "B", 9)
        self.set_text_color(120)
        self.cell(0, 8, "Data Analytics Using Real-World Datasets", align="R")
        self.ln(10)

    def footer(self):
        self.set_y(-14)
        self.set_font("Helvetica", "", 8)
        self.set_text_color(120)
        self.cell(0, 8, f"Page {self.page_no()}", align="C")


def _h(pdf, text):
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 13)
    pdf.set_text_color(20, 60, 120)
    pdf.cell(0, 8, _t(text), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)


def _p(pdf, text, size=10):
    pdf.set_font("Helvetica", "", size)
    pdf.multi_cell(0, 5.5, _t(text), new_x="LMARGIN", new_y="NEXT")


def _table(pdf, df: pd.DataFrame, max_rows=10, max_cols=6):
    df = df.head(max_rows).iloc[:, :max_cols]
    cells = df.map(lambda v: f"{v:.3g}" if isinstance(v, float) else str(v))
    lens = [min(max([len(str(c))] + [len(x) for x in cells[c]]), 40) + 3 for c in df.columns]
    total = pdf.w - pdf.l_margin - pdf.r_margin
    widths = [total * n / sum(lens) for n in lens]
    pdf.set_font("Helvetica", "B", 8)
    pdf.set_fill_color(230, 236, 245)
    for c, w in zip(df.columns, widths):
        pdf.cell(w, 6, _t(str(c)), border=1, fill=True)
    pdf.ln()
    pdf.set_font("Helvetica", "", 8)
    for _, row in cells.iterrows():
        for v, w in zip(row, widths):
            pdf.cell(w, 6, _t(v)[:45], border=1)
        pdf.ln()


def _fig(pdf, fig, width=170):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    pdf.image(buf, w=width)
    pdf.ln(2)


def build_pdf(s: dict) -> bytes:
    pdf = _PDF()
    pdf.set_auto_page_break(True, 15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 12, "Analytics Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    pdf.cell(0, 7, _t(f"Dataset: {s.get('name', 'unknown')}   |   {date.today():%d %B %Y}"),
             new_x="LMARGIN", new_y="NEXT")

    df = s.get("df")
    if df is not None:
        _h(pdf, "1. Data overview")
        _p(pdf, f"{len(df):,} rows and {df.shape[1]} columns "
                f"({len(df.select_dtypes('number').columns)} numeric). "
                f"Missing values now: {int(df.isna().sum().sum()):,}.")
        if s.get("clean_log"):
            _p(pdf, "Cleaning done: " + ", ".join(f"{k.replace('_', ' ')} = {v}"
                                                  for k, v in s["clean_log"].items()))
        num = df.select_dtypes("number")
        if not num.empty:
            _table(pdf, num.describe().T.reset_index().rename(columns={"index": "column"})
                   [["column", "mean", "std", "min", "50%", "max"]], max_rows=12)

    r = s.get("clf")
    if r:
        _h(pdf, f"2. Prediction: {s.get('clf_target', '')}")
        _p(pdf, f"Accuracy {r['accuracy']:.1%}, precision {r['precision']:.1%}, recall {r['recall']:.1%}, "
                f"F1 {r['f1']:.1%}" + (f", AUC {r['auc']:.3f}" if "auc" in r else "") +
           f". Always guessing the most common answer would score {r['baseline']:.1%}.")
        imp = r["importance"].head(10).sort_values("importance")
        fig, ax = plt.subplots(figsize=(6, 3))
        ax.barh(imp["feature"], imp["importance"], color="#2b6cb0")
        ax.set_title("Most important columns")
        _fig(pdf, fig, 140)

    cp = s.get("cluster_profile")
    if cp is not None:
        _h(pdf, "3. Clustering (hidden groups)")
        _p(pdf, f"K-Means found {len(cp)} groups. Average values per group:")
        _table(pdf, cp.reset_index(), max_rows=8, max_cols=7)
        cl = s.get("clustered")
        if cl is not None:
            smp = cl.sample(min(len(cl), 2000), random_state=1)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            for k, g in smp.groupby("cluster"):
                ax.scatter(g["pc1"], g["pc2"], s=8, alpha=.6, label=f"Group {k}")
            ax.legend()
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            _fig(pdf, fig, 140)

    rules = s.get("rules")
    if rules is not None and len(rules):
        _h(pdf, "4. Association rules")
        _p(pdf, f"{len(rules)} rules found. Top rules by lift (lift above 1 = bought together more than chance):")
        _table(pdf, rules, max_rows=10, max_cols=5)

    tx = s.get("text")
    if tx:
        _h(pdf, "5. Text mining")
        _p(pdf, f"Accuracy {tx['accuracy']:.1%} (guessing the common label: {tx['baseline']:.1%}).")
        for cl, words in tx["top_words"].items():
            _p(pdf, f"Words pointing to '{cl}': " + ", ".join(words[:10]))

    return bytes(pdf.output())
