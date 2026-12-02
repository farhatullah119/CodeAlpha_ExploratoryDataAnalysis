# EDA Report: Wisconsin Diagnostic Breast Cancer

## 1. Questions asked before touching the data

1. Is the data clean enough to analyse (missing values, duplicates, wrong types)?
2. How balanced are the two diagnoses (benign vs malignant)?
3. Which of the 30 measurements differ most between malignant and benign tumours, and is the difference statistically reliable?
4. Are the measurements independent, or do they repeat the same information?
5. Are there unusual patients (outliers or anomalies), and do they matter clinically?
6. What must be fixed before building a prediction model?

## 2. Structure

- **569 patients, 30 numeric measurements** plus an id and the diagnosis label (see `outputs/variable_types.csv`).
- Ten properties of the cell nuclei (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, fractal dimension), each stored three ways: **mean**, **standard error** and **worst** (largest value).
- All measurements are continuous floats. Their spreads differ by a factor of **215,171×** (worst area vs fractal dimension error), so scaling is needed for distance-based methods.

## 3. Data quality

| Check | Result |
|---|---|
| Missing values | **0** |
| Duplicate rows | **0** |
| Constant columns | **0** |
| Strongly skewed variables (skew > 1) | **22** of 30 |
| Variable pairs with \|r\| > 0.9 | **21** |
| Most outliers in one variable | **65** (area error) |

The data is complete and duplicate-free, but it is **heavily redundant** and **skewed** (21 variable pairs correlate above 0.9; for example mean radius and mean perimeter, r = 0.998).

![Data quality](../figures/05_data_quality.png)

![Class balance](../figures/01_class_balance.png)

## 4. Patterns and trends

- Malignant tumours make up **37.3%** of patients.
- **20 of 30** measurements show a large difference between classes (|rank-biserial| ≥ 0.5). The strongest: **worst perimeter** (0.95), **worst radius** (0.94), **worst area** (0.94), **worst concave points** (0.93), **mean concave points** (0.93).
- In every one of these, malignant tumours have **higher** values: larger, more irregular nuclei with more concave points.
- The variables hold far fewer than 30 independent signals: **7 principal components** retain 90% of the variance, and PC1 alone (44%) nearly separates the classes.

![Distributions](../figures/02_top_distributions.png)

![Correlations](../figures/04_correlation_heatmap.png)

![PCA](../figures/06_pca_and_anomalies.png)

![Best two features](../figures/07_best_two_features.png)

## 5. Hypothesis tests

**H0:** a measurement has the same distribution in malignant and benign tumours. **H1:** it differs.

- **Test choice:** Shapiro-Wilk rejects normality in at least one class for **30 of 30** variables, so I used the **Mann-Whitney U** test (no normality assumption) instead of a t-test, with Cohen's d for context.
- **Multiple testing:** 30 tests were run, so p-values are Holm-adjusted.
- **Result:** **26 of 30** variables differ significantly (adjusted p < 0.05). The weakest separators are smoothness error (p = 0.64), mean fractal dimension (p = 1), texture error (p = 1).
- Statistical significance is not the same as usefulness: with 569 patients, even small differences become significant, so effect size matters more (chart below).

![Effect sizes](../figures/03_effect_sizes.png)

Top 10 variables (full table in `outputs/hypothesis_tests.csv`):

| Variable | Median malignant | Median benign | Cohen's d | Rank-biserial | Adj. p |
|---|---|---|---|---|---|
| worst perimeter | 138 | 86.9 | 2.60 | 0.95 | 7.7e-79 |
| worst radius | 20.6 | 13.3 | 2.54 | 0.94 | 3.3e-77 |
| worst area | 1.3e+03 | 547 | 2.23 | 0.94 | 5.0e-77 |
| worst concave points | 0.182 | 0.0743 | 2.69 | 0.93 | 5.0e-76 |
| mean concave points | 0.0863 | 0.0234 | 2.55 | 0.93 | 2.6e-75 |
| mean perimeter | 114 | 78.2 | 2.29 | 0.89 | 8.9e-70 |
| mean area | 932 | 458 | 2.08 | 0.88 | 3.7e-67 |
| mean concavity | 0.151 | 0.0371 | 2.00 | 0.88 | 5.0e-67 |
| mean radius | 17.3 | 12.2 | 2.21 | 0.88 | 5.9e-67 |
| area error | 58.5 | 19.6 | 1.35 | 0.85 | 1.2e-63 |

## 6. Anomalies

Isolation Forest (3% contamination) flagged **18** unusual patients. **89%** of them are malignant, versus 37% overall, so these extreme values look like genuinely large, irregular tumours rather than recording errors (this cannot be confirmed without the source records). I would keep them, and check them with a domain expert before removing anything.

## 7. Issues to fix before modelling

1. **Multicollinearity:** drop or combine redundant size variables (keep one of radius / perimeter / area), or use PCA / regularisation.
2. **Skew:** log-transform the right-skewed variables if using linear or distance-based models.
3. **Scale:** standardise features (spreads differ by orders of magnitude).
4. **Class imbalance:** 37% vs 63% is mild; use stratified splits and report recall for the malignant class, not accuracy alone.
5. **Sample size:** 569 patients from one source; validate on an external dataset before any clinical claim.
6. **Non-independence:** mean, standard error and worst values are all derived from the same image, so they are not independent evidence. Each row is one patient, so there is no repeated-patient leakage.

## 8. Limitations

This is exploratory analysis. Associations found here describe this dataset only; they are not a diagnostic tool.
