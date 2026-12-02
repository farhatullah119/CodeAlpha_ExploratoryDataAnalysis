<h1 align="center">🔍 CodeAlpha Exploratory Data Analysis</h1>
<p align="center">
  A full EDA of the real-world <b>Wisconsin Diagnostic Breast Cancer</b> dataset:<br>
  questions first, then structure, quality checks, patterns, hypothesis tests and anomalies.
</p>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/pandas-EDA-150458?logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/SciPy-hypothesis%20tests-8CAAE6?logo=scipy&logoColor=white" alt="SciPy">
  <img src="https://img.shields.io/badge/scikit--learn-PCA%20%2B%20anomalies-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/CodeAlpha-Internship-e76f51" alt="CodeAlpha">
</p>
<p align="center"><b>Author:</b> <a href="https://github.com/farhatullah119">farhatullah119</a></p>

---

## 🎯 Dataset
**Wisconsin Diagnostic Breast Cancer (UCI)**: 569 patients, 30 measurements of cell nuclei computed from digitised images of fine-needle aspirates, labelled *benign* (357) or *malignant* (212). It is real clinical data, bundled with scikit-learn, so the project runs offline.

## ❓ Questions asked first
1. Is the data clean enough to analyse?
2. How balanced are the two diagnoses?
3. Which measurements differ most between malignant and benign tumours, and is that reliable?
4. Do the measurements repeat the same information?
5. Are there unusual patients, and do they matter?
6. What must be fixed before modelling?

## 📌 Key findings
| Area | Finding |
|---|---|
| **Quality** | 0 missing values, 0 duplicates, but **22 of 30** variables are strongly skewed and **21** variable pairs correlate above 0.9 |
| **Balance** | 37% malignant, 63% benign: mild imbalance |
| **Patterns** | **20 of 30** measurements differ strongly between classes; the best are worst perimeter, radius, area and concave points. Malignant values are higher in every one of them |
| **Redundancy** | **7 principal components** keep 90% of the information in 30 variables |
| **Hypothesis tests** | Mann-Whitney U with Holm correction: **26 of 30** variables differ significantly (normality fails, so no t-tests) |
| **Anomalies** | Isolation Forest flags 18 patients, **89% malignant**: extreme but plausible tumours, kept rather than deleted |

Full write-up with tables: **[outputs/EDA_REPORT.md](outputs/EDA_REPORT.md)**

## 🖼 Gallery
<p align="center">
  <img src="figures/02_top_distributions.png" width="95%" alt="Top distributions">
</p>
<p align="center">
  <img src="figures/06_pca_and_anomalies.png" width="95%" alt="PCA and anomalies">
</p>
<p align="center">
  <img src="figures/04_correlation_heatmap.png" width="48%" alt="Correlation heatmap">
  <img src="figures/03_effect_sizes.png" width="48%" alt="Effect sizes">
</p>
<p align="center">
  <img src="figures/05_data_quality.png" width="95%" alt="Skewness and outliers">
</p>

## 🧪 Methods
- **Structure:** dtypes, descriptive statistics, skewness, kurtosis.
- **Quality:** missing values, duplicates, IQR outliers, correlation pairs, scale differences.
- **Hypothesis tests:** Shapiro-Wilk (normality), Levene (variance), Mann-Whitney U (difference), rank-biserial correlation and Cohen's d (effect size), Holm correction for 30 tests.
- **Patterns:** KDE distributions, clustered correlations, PCA.
- **Anomalies:** Isolation Forest on standardised features.

## 🚀 Run it
```bash
pip install -r requirements.txt
python eda.py                                   # runs on the bundled dataset
python eda.py --data your.csv --target label --positive yes --id id   # any two-class CSV
```

## 🗂 Structure
```
eda.py                  full analysis pipeline
src/style.py            shared chart style
data/wdbc.csv           dataset
figures/                7 charts
outputs/                EDA_REPORT.md, hypothesis_tests.csv, descriptive_statistics.csv,
                        variable_types.csv, high_correlation_pairs.csv, flagged_anomalies.csv
```

## ⚠️ Limitations
Exploratory analysis only. Findings describe this one dataset of 569 patients and are **not a diagnostic tool**.

## 📄 License
MIT, see [LICENSE](LICENSE).

---
<p align="center">Built for the <b>CodeAlpha</b> internship · <a href="https://github.com/farhatullah119">@farhatullah119</a></p>
