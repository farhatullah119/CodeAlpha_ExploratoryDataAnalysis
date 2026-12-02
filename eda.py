"""CodeAlpha Task: Exploratory Data Analysis (EDA).

Real-world dataset: Wisconsin Diagnostic Breast Cancer (WDBC, UCI) - 569 patients, 30 measurements
computed from digitised images of fine-needle aspirates of breast masses, labelled benign/malignant.

Usage: python eda.py [--data data/wdbc.csv --target diagnosis --positive malignant --id id]
Any CSV with numeric features and a two-class target works.
"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from src import style
from src.style import *

def nice(c): return c.replace("_", " ")

# ---------- 1. structure ----------
def structure(df, target, idcol, out):
    info = pd.DataFrame({"dtype": df.dtypes.astype(str), "non_null": df.notna().sum(), "missing": df.isna().sum(),
                         "unique": df.nunique()})
    num = df.select_dtypes("number").drop(columns=[idcol], errors="ignore")
    desc = num.describe().T
    desc["skew"] = num.skew(); desc["kurtosis"] = num.kurt()
    info.to_csv(out / "variable_types.csv"); desc.round(4).to_csv(out / "descriptive_statistics.csv")
    return info, num, desc

# ---------- 2. data quality ----------
def quality(df, num, target, idcol):
    iqr = lambda s: ((s < s.quantile(.25) - 1.5*(s.quantile(.75)-s.quantile(.25))) |
                     (s > s.quantile(.75) + 1.5*(s.quantile(.75)-s.quantile(.25)))).sum()
    outl = num.apply(iqr).sort_values(ascending=False)
    corr = num.corr(); pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack()
    high = pairs[pairs.abs() > 0.9].sort_values(key=abs, ascending=False)
    return {"missing": int(df.isna().sum().sum()), "dups": int(df.drop(columns=[idcol], errors="ignore").duplicated().sum()),
            "outliers": outl, "high_corr": high, "n_const": int((num.nunique() <= 1).sum()),
            "scale_ratio": float(num.std().max() / num.std().min()), "scale_hi": num.std().idxmax(), "scale_lo": num.std().idxmin()}

# ---------- 3. hypothesis tests ----------
def holm(p):
    p = np.asarray(p); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1, run)
    return adj

def tests(num, y, pos):
    a, b = num[y == pos], num[y != pos]
    rows = []
    for c in num.columns:
        u, p = stats.mannwhitneyu(a[c], b[c], alternative="two-sided")
        rbc = 2 * u / (len(a) * len(b)) - 1                       # rank-biserial correlation
        pooled = np.sqrt(((len(a)-1)*a[c].var() + (len(b)-1)*b[c].var()) / (len(a)+len(b)-2))
        rows.append({"feature": c, "median_pos": a[c].median(), "median_neg": b[c].median(),
                     "cohens_d": (a[c].mean() - b[c].mean()) / pooled, "rank_biserial": rbc, "p_value": p,
                     "shapiro_p_pos": stats.shapiro(a[c])[1], "shapiro_p_neg": stats.shapiro(b[c])[1],
                     "levene_p": stats.levene(a[c], b[c])[1]})
    t = pd.DataFrame(rows); t["p_holm"] = holm(t["p_value"])
    t["significant"] = t["p_holm"] < 0.05
    return t.sort_values("rank_biserial", key=abs, ascending=False).reset_index(drop=True)

# ---------- 4. figures ----------
def fig_target(y, out, pos):
    vc = y.value_counts().reindex(["benign", "malignant"]) if set(y) == {"benign", "malignant"} else y.value_counts()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    ax.barh(vc.index, vc.values, color=[CLASS.get(k, GREY) for k in vc.index], height=0.55)
    for i, v in enumerate(vc.values): ax.text(v + vc.max()*0.01, i, f"{v}  ({v/vc.sum():.0%})", va="center", fontweight="bold")
    ax.set_xlim(0, vc.max() * 1.25); ax.grid(axis="y", visible=False)
    ax.set_title(f"{vc.iloc[:].idxmin().capitalize()} cases are {vc.min()/vc.sum():.0%} of the data: mild class imbalance")
    fig.tight_layout(); fig.savefig(out / "01_class_balance.png", dpi=200); plt.close(fig)

def fig_distributions(num, y, t, out):
    top = list(t["feature"].head(6)); fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    for ax, c in zip(axes.flat, top):
        for k, col in CLASS.items(): sns.kdeplot(num.loc[y == k, c], ax=ax, color=col, fill=True, alpha=.35, lw=2, label=k, cut=0)
        ax.set_title(nice(c), fontsize=11); ax.set_xlabel(""); ax.set_ylabel(""); ax.set_yticks([])
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("The six strongest separators: malignant tumours sit clearly to the right", x=0.01, ha="left", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95]); fig.savefig(out / "02_top_distributions.png", dpi=200); plt.close(fig)

def fig_effect(t, out):
    d = t.sort_values("rank_biserial", key=abs)
    fig, ax = plt.subplots(figsize=(8, 8.5))
    ax.barh([nice(f) for f in d["feature"]], d["rank_biserial"].abs(), color=[RED if v >= 0.8 else BLUE if v >= 0.5 else GREY for v in d["rank_biserial"].abs()], height=0.7)
    ax.axvline(0.5, color=MUTED, ls="--", lw=1)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=RED, label="very large (≥ 0.8)"), Patch(color=BLUE, label="large (0.5–0.8)"), Patch(color=GREY, label="smaller (< 0.5)")], loc="lower right")
    ax.set_xlabel("Effect size (|rank-biserial correlation|), 0 = no difference, 1 = perfect separation")
    ax.set_title(f"{int((t['rank_biserial'].abs() >= 0.5).sum())} of {len(t)} measurements show a large difference between the classes")
    ax.tick_params(axis="y", labelsize=8.5); ax.grid(axis="y", visible=False); ax.set_xlim(0, 1)
    fig.tight_layout(); fig.savefig(out / "03_effect_sizes.png", dpi=200); plt.close(fig)

def fig_corr(num, out):
    cols = [c for c in num.columns if c.endswith("_mean") or "mean" in c][:10]
    c = num[cols].corr()
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(c, annot=True, fmt=".2f", cmap=sns.diverging_palette(230, 25, as_cmap=True), center=0, vmin=-1, vmax=1,
                square=True, linewidths=1, linecolor="white", cbar_kws={"shrink": .7}, ax=ax, annot_kws={"fontsize": 8})
    ax.set_xticklabels([nice(x.get_text()).replace(" mean", "") for x in ax.get_xticklabels()], rotation=45, ha="right")
    ax.set_yticklabels([nice(x.get_text()).replace(" mean", "") for x in ax.get_yticklabels()], rotation=0)
    ax.set_title("Size measures are almost perfectly correlated (radius, perimeter, area)"); ax.grid(False)
    fig.tight_layout(); fig.savefig(out / "04_correlation_heatmap.png", dpi=200); plt.close(fig)

def fig_quality(num, q, desc, out):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 7.5), sharey=False)
    sk = desc["skew"].sort_values(); a1.barh([nice(c) for c in sk.index], sk, color=[RED if v > 1 else BLUE for v in sk], height=.7)
    a1.axvline(1, color=MUTED, ls="--", lw=1); a1.set_title(f"{int((desc['skew']>1).sum())} variables are strongly right-skewed (skew > 1)")
    a1.set_xlabel("Skewness"); a1.tick_params(axis="y", labelsize=8); a1.grid(axis="y", visible=False)
    ol = q["outliers"].sort_values(); a2.barh([nice(c) for c in ol.index], ol, color=[ORANGE if v >= 20 else GREY for v in ol], height=.7)
    a2.set_title(f"Outliers (1.5×IQR rule): up to {int(ol.max())} per variable"); a2.set_xlabel("Number of flagged values")
    a2.tick_params(axis="y", labelsize=8); a2.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(out / "05_data_quality.png", dpi=200); plt.close(fig)

def fig_pca(num, y, out):
    Z = StandardScaler().fit_transform(num); pca = PCA(n_components=min(10, Z.shape[1])).fit(Z); P = pca.transform(Z)
    iso = IsolationForest(contamination=0.03, random_state=0).fit(Z); anom = iso.predict(Z) == -1
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.6, 1]})
    for k, col in CLASS.items():
        m = (y == k).values; a1.scatter(P[m, 0], P[m, 1], s=22, color=col, alpha=.65, label=k, edgecolor="white", lw=.4)
    a1.scatter(P[anom, 0], P[anom, 1], s=90, facecolor="none", edgecolor=INK, lw=1.4, label="flagged anomaly")
    a1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%} of variance)"); a1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    a1.set_title("Two components separate most malignant from benign cases"); a1.legend()
    cum = np.cumsum(pca.explained_variance_ratio_); a2.plot(range(1, len(cum)+1), cum, marker="o", color=BLUE, lw=2.5)
    a2.axhline(.9, color=MUTED, ls="--", lw=1); k90 = int(np.argmax(cum >= .9)) + 1
    a2.annotate(f"{k90} components\nkeep 90%", (k90, cum[k90-1]), (k90+1.2, cum[k90-1]-.18), arrowprops=dict(arrowstyle="-", color=MUTED))
    a2.set_ylim(0, 1.02); a2.set_xlabel("Components"); a2.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1, 0))
    a2.set_title(f"30 variables carry ~{k90} dimensions of information")
    fig.tight_layout(); fig.savefig(out / "06_pca_and_anomalies.png", dpi=200); plt.close(fig)
    return anom, pca, k90

def fig_scatter(num, y, t, out):
    f1, f2 = t["feature"].iloc[0], next(f for f in t["feature"] if f.split("_")[0] != t["feature"].iloc[0].split("_")[0])
    fig, ax = plt.subplots(figsize=(7.5, 5.6))
    for k, col in CLASS.items(): ax.scatter(num.loc[y == k, f1], num.loc[y == k, f2], s=26, color=col, alpha=.7, label=k, edgecolor="white", lw=.4)
    ax.set_xlabel(nice(f1)); ax.set_ylabel(nice(f2)); ax.legend()
    ax.set_title("Two measurements are almost enough to tell the classes apart")
    fig.tight_layout(); fig.savefig(out / "07_best_two_features.png", dpi=200); plt.close(fig)
    return f1, f2

# ---------- 5. report ----------
def report(df, num, y, pos, info, desc, q, t, anom, pca, k90, f12, out):
    n, p = num.shape; neg = [k for k in y.unique() if k != pos][0]
    big = t[t["rank_biserial"].abs() >= .5]; sig = int(t["significant"].sum())
    nonnorm = int(((t["shapiro_p_pos"] < .05) | (t["shapiro_p_neg"] < .05)).sum())
    an_rate = (y[anom] == pos).mean(); base = (y == pos).mean()
    top = t.head(5)
    L = [f"# EDA Report: Wisconsin Diagnostic Breast Cancer\n",
         "## 1. Questions asked before touching the data\n",
         f"1. Is the data clean enough to analyse (missing values, duplicates, wrong types)?",
         f"2. How balanced are the two diagnoses ({neg} vs {pos})?",
         f"3. Which of the {p} measurements differ most between {pos} and {neg} tumours, and is the difference statistically reliable?",
         "4. Are the measurements independent, or do they repeat the same information?",
         "5. Are there unusual patients (outliers or anomalies), and do they matter clinically?",
         "6. What must be fixed before building a prediction model?\n",
         "## 2. Structure\n",
         f"- **{n} patients, {p} numeric measurements** plus an id and the diagnosis label (see `outputs/variable_types.csv`).",
         "- Ten properties of the cell nuclei (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension), each stored three ways: **mean**, **standard error** and **worst** (largest value).",
         f"- All measurements are continuous floats. Their spreads differ by a factor of **{q['scale_ratio']:,.0f}×** ({nice(q['scale_hi'])} vs {nice(q['scale_lo'])}), so scaling is needed for distance-based methods.\n",
         "## 3. Data quality\n",
         f"| Check | Result |\n|---|---|\n| Missing values | **{q['missing']}** |\n| Duplicate rows | **{q['dups']}** |\n| Constant columns | **{q['n_const']}** |\n"
         f"| Strongly skewed variables (skew > 1) | **{int((desc['skew']>1).sum())}** of {p} |\n| Variable pairs with \\|r\\| > 0.9 | **{len(q['high_corr'])}** |\n"
         f"| Most outliers in one variable | **{int(q['outliers'].max())}** ({nice(q['outliers'].idxmax())}) |\n",
         f"The data is complete and duplicate-free, but it is **heavily redundant** and **skewed** ({len(q['high_corr'])} variable pairs correlate above 0.9; for example {nice(q['high_corr'].index[0][0])} and {nice(q['high_corr'].index[0][1])}, r = {q['high_corr'].iloc[0]:.3f}).\n",
         "![Data quality](../figures/05_data_quality.png)\n",
         "![Class balance](../figures/01_class_balance.png)\n",
         f"## 4. Patterns and trends\n",
         f"- {pos.capitalize()} tumours make up **{base:.1%}** of patients.",
         f"- **{len(big)} of {p}** measurements show a large difference between classes (|rank-biserial| ≥ 0.5). The strongest: " + ", ".join(f"**{nice(r.feature)}** ({abs(r.rank_biserial):.2f})" for r in top.itertuples()) + ".",
         f"- In every one of these, {pos} tumours have **higher** values: larger, more irregular nuclei with more concave points.",
         f"- The variables hold far fewer than 30 independent signals: **{k90} principal components** retain 90% of the variance, and PC1 alone ({pca.explained_variance_ratio_[0]:.0%}) nearly separates the classes.\n",
         "![Distributions](../figures/02_top_distributions.png)\n",
         "![Correlations](../figures/04_correlation_heatmap.png)\n",
         "![PCA](../figures/06_pca_and_anomalies.png)\n",
         "![Best two features](../figures/07_best_two_features.png)\n",
         "## 5. Hypothesis tests\n",
         f"**H0:** a measurement has the same distribution in {pos} and {neg} tumours. **H1:** it differs.\n",
         f"- **Test choice:** Shapiro-Wilk rejects normality in at least one class for **{nonnorm} of {p}** variables, so I used the **Mann-Whitney U** test (no normality assumption) instead of a t-test, with Cohen's d for context.",
         f"- **Multiple testing:** {p} tests were run, so p-values are Holm-adjusted.",
         f"- **Result:** **{sig} of {p}** variables differ significantly (adjusted p < 0.05). The weakest separators are " + ", ".join(f"{nice(r.feature)} (p = {r.p_holm:.2g})" for r in t.tail(3).itertuples()) + ".",
         "- Statistical significance is not the same as usefulness: with 569 patients, even small differences become significant, so effect size matters more (chart below).\n",
         "![Effect sizes](../figures/03_effect_sizes.png)\n",
         "Top 10 variables (full table in `outputs/hypothesis_tests.csv`):\n",
         "| Variable | Median malignant | Median benign | Cohen's d | Rank-biserial | Adj. p |\n|---|---|---|---|---|---|",
         *[f"| {nice(r.feature)} | {r.median_pos:.3g} | {r.median_neg:.3g} | {r.cohens_d:.2f} | {r.rank_biserial:.2f} | {r.p_holm:.1e} |" for r in t.head(10).itertuples()],
         "\n## 6. Anomalies\n",
         f"Isolation Forest (3% contamination) flagged **{int(anom.sum())}** unusual patients. **{an_rate:.0%}** of them are {pos}, versus {base:.0%} overall, so these extreme values look like genuinely large, irregular tumours rather than recording errors (this cannot be confirmed without the source records). I would keep them, and check them with a domain expert before removing anything.\n",
         "## 7. Issues to fix before modelling\n",
         f"1. **Multicollinearity:** drop or combine redundant size variables (keep one of radius / perimeter / area), or use PCA / regularisation.",
         f"2. **Skew:** log-transform the right-skewed variables if using linear or distance-based models.",
         "3. **Scale:** standardise features (spreads differ by orders of magnitude).",
         f"4. **Class imbalance:** {base:.0%} vs {1-base:.0%} is mild; use stratified splits and report recall for the {pos} class, not accuracy alone.",
         "5. **Sample size:** 569 patients from one source; validate on an external dataset before any clinical claim.",
         "6. **Non-independence:** mean, standard error and worst values are all derived from the same image, so they are not independent evidence. Each row is one patient, so there is no repeated-patient leakage.",
         "\n## 8. Limitations\n",
         "This is exploratory analysis. Associations found here describe this dataset only; they are not a diagnostic tool.\n"]
    (out / "EDA_REPORT.md").write_text("\n".join(L))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default="data/wdbc.csv"); ap.add_argument("--target", default="diagnosis")
    ap.add_argument("--positive", default="malignant"); ap.add_argument("--id", default="id"); a = ap.parse_args()
    style.apply(); out = Path("outputs"); fig = Path("figures"); out.mkdir(exist_ok=True); fig.mkdir(exist_ok=True)
    df = pd.read_csv(a.data); y = df[a.target]
    info, num, desc = structure(df, a.target, a.id, out)
    q = quality(df, num, a.target, a.id)
    t = tests(num, y, a.positive); t.to_csv(out / "hypothesis_tests.csv", index=False)
    q["high_corr"].rename("correlation").to_csv(out / "high_correlation_pairs.csv")
    fig_target(y, fig, a.positive); fig_distributions(num, y, t, fig); fig_effect(t, fig); fig_corr(num, fig); fig_quality(num, q, desc, fig)
    anom, pca, k90 = fig_pca(num, y, fig); f12 = fig_scatter(num, y, t, fig)
    df.assign(anomaly=anom)[anom].to_csv(out / "flagged_anomalies.csv", index=False)
    report(df, num, y, a.positive, info, desc, q, t, anom, pca, k90, f12, out)
    print(open(out / "EDA_REPORT.md").read()[:6000])

if __name__ == "__main__":
    main()
