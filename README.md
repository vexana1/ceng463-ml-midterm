# CENG 463 – Machine Learning: Take-Home Midterm (Fall 2026)

Leakage-aware study of classification (UCI Bank Marketing), regression (California Housing),
tree ensembles, robustness and model selection.

## Layout
```
src/                 shared code: seed & paths (config.py), data loading + fixed splits (data.py),
                     leakage-safe preprocessing pipelines (pipeline.py), metrics/helpers (utils.py)
notebooks/           one executed notebook per topic (see table below)
notebooks/scripts/   plain-Python sources of the notebooks ("# %%" cells)
data/raw/            Bank Marketing (UCI, CC BY 4.0) and California Housing (scikit-learn cache)
data/splits/         row indices of the fixed train/validation/test partitions (seed 42)
results/tables/      the result tables behind the report's tables (.csv); all other
                     intermediate tables are shown in the executed notebooks
results/figures/     the six figures used in the report (.png); all other plots are shown
                     in the executed notebooks
report/              IEEE-style LaTeX report (main.tex) and the six figures it uses
tools/               py2nb.py (builds notebooks from notebooks/scripts), classification_summary.py
```

## Notebooks
| Notebook | Exam question | Content |
|---|---|---|
| `data_preparation.ipynb` | Question 1 | data audit, stratified vs random sampling, leakage-safe pipeline, leakage demonstration |
| `classification.ipynb` | Question 2 | Logistic Regression, Naive Bayes, k-NN, threshold tuning, class imbalance, error analysis |
| `regression.ipynb` | Question 3 | OLS, Ridge, Lasso, trees; complexity curves; regularisation; residual analysis |
| `tree_ensembles.ipynb` | Question 4 | decision tree, random forest, AdaBoost, gradient boosting; feature importance |
| `model_selection.ipynb` | Question 5 | CV comparison, robustness, paired bootstrap, multi-criteria selection, final test evaluation |

## Reproduce
```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace data_preparation.ipynb   # run first (creates the fixed splits)
jupyter nbconvert --to notebook --execute --inplace classification.ipynb
jupyter nbconvert --to notebook --execute --inplace regression.ipynb
jupyter nbconvert --to notebook --execute --inplace tree_ensembles.ipynb
jupyter nbconvert --to notebook --execute --inplace model_selection.ipynb   # loads the test set once
cd ..
python tools/classification_summary.py   # validation summary of all eight classifiers
```
To rebuild a notebook from its source: `python tools/py2nb.py notebooks/scripts/classification.py notebooks/classification.ipynb`.

## Protocol (summary)
* Fixed seed 42; stratified 60/20/20 split for classification, random 60/20/20 for regression.
* All imputation, scaling, encoding, discretisation and feature selection are fitted inside scikit-learn
  pipelines, i.e. on training folds only.
* Hyper-parameters chosen by 5-fold CV on the training partition; validation partition for analysis;
  test partition used once, at the end (final evaluation).

## Environment
* Hardware: Intel Core i9-13900HX (32 logical cores), 32 GB RAM, Windows 11 Pro.
* Software: Python 3.10.0, scikit-learn 1.7.2, pandas 2.3.3, NumPy 2.2.6, SciPy 1.15.3, Matplotlib 3.10.9 (see `requirements.txt`).
* Runtime: about 25 minutes for all notebooks (grid searches run folds in parallel).
