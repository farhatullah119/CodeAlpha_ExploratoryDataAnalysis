import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy import stats

st.set_page_config(page_title="WDBC EDA - CodeAlpha", layout="wide")
st.title("🔬 Wisconsin Breast Cancer - EDA Dashboard")
st.markdown("**CodeAlpha Task | 569 patients | 30 measurements | Benign vs Malignant**")

# Load data
@st.cache_data
def load():
    df = pd.read_csv("data/wdbc.csv")
    return df

df = load()
target = "diagnosis"
pos = "malignant"

# Sidebar
st.sidebar.header("Filters")
classes = st.sidebar.multiselect("Select Diagnosis", df[target].unique(), default=list(df[target].unique()))
df_f = df[df[target].isin(classes)]
num = df_f.select_dtypes("number").drop(columns=["id"], errors="ignore")
y = df_f[target]

# KPIs
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Patients", len(df_f))
c2.metric("Malignant", int((y==pos).sum()))
c3.metric("Benign", int((y!=pos).sum()))
c4.metric("Missing Values", int(df_f.isna().sum().sum()))

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📈 Distributions", "🔗 Correlation & PCA", "📋 Data Table"])

with tab1:
    st.subheader("Class Balance")
    fig, ax = plt.subplots(figsize=(7,3.5))
    vc = y.value_counts()
    ax.barh(vc.index, vc.values, color=["#2ecc71" if k=="benign" else "#e74c3c" for k in vc.index])
    for i, v in enumerate(vc.values):
        ax.text(v+5, i, f"{v} ({v/len(y):.0%})", va="center", fontweight="bold")
    st.pyplot(fig)
    st.info(f"Malignant cases are {(y==pos).mean():.1%} - mild class imbalance. Stratified split needed for modelling.")

    st.subheader("Descriptive Statistics")
    st.dataframe(num.describe().T.style.background_gradient(cmap="Blues"))

with tab2:
    st.subheader("Top Separators - Which feature differs most?")
    # Mann-Whitney effect size
    rows=[]
    for c in num.columns:
        a = num[y==pos][c]; b = num[y!=pos][c]
        u, p = stats.mannwhitneyu(a,b)
        rbc = 2*u/(len(a)*len(b))-1
        rows.append({"feature": c, "rank_biserial": abs(rbc), "median_malignant": a.median(), "median_benign": b.median()})
    t = pd.DataFrame(rows).sort_values("rank_biserial", ascending=False)
    st.dataframe(t.head(10))

    feat = st.selectbox("Choose feature to see distribution", t["feature"].head(10).tolist())
    fig, ax = plt.subplots(figsize=(8,4))
    for k, col in [("benign","#2ecc71"), ("malignant","#e74c3c")]:
        sns.kdeplot(num.loc[y==k, feat], ax=ax, color=col, fill=True, alpha=0.35, label=k)
    ax.set_title(f"Distribution: {feat}")
    ax.legend()
    st.pyplot(fig)

with tab3:
    st.subheader("Correlation Heatmap (Mean features)")
    cols = [c for c in num.columns if "mean" in c][:10]
    fig, ax = plt.subplots(figsize=(9,7))
    sns.heatmap(num[cols].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("Radius, Perimeter, Area are almost perfectly correlated")
    st.pyplot(fig)

    st.subheader("PCA - 2D View")
    Z = StandardScaler().fit_transform(num)
    pca = PCA(n_components=2).fit(Z)
    P = pca.transform(Z)
    fig, ax = plt.subplots(figsize=(8,5))
    for k, col in [("benign","#2ecc71"), ("malignant","#e74c3c")]:
        m = (y==k).values
        ax.scatter(P[m,0], P[m,1], c=col, alpha=0.6, label=k, s=25)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.0%})")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.0%})")
    ax.legend(); ax.set_title("PC1 almost separates the classes")
    st.pyplot(fig)

with tab4:
    st.subheader("Raw Data")
    st.dataframe(df_f, use_container_width=True)
    st.download_button("Download Filtered Data", df_f.to_csv(index=False), "filtered_wdbc.csv")

st.markdown("---")
st.markdown("**Key Findings:** 1) No missing values 2) Heavy multicollinearity 3) Skewed variables need log-transform 4) Scaling needed before modelling")
