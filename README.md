# Room Occupancy Detection from Environmental Sensors

CMP6202 Artificial Intelligence and Machine Learning (Birmingham City University), individual coursework.

A binary classifier predicts whether an office room is **occupied** from minute-level temperature, humidity,
light and CO2 readings. Typical uses are demand-controlled heating, ventilation and lighting in smart buildings.

## Results (unseen test week, 11-18 Feb 2015)

| Model (tuned) | F1 | Precision | Recall | ROC-AUC | MCC |
|---|---|---|---|---|---|
| Majority-class baseline | 0.000 | 0.000 | 0.000 | 0.500 | 0.000 |
| **Logistic Regression (selected by CV)** | **0.978** | 0.961 | 0.995 | 0.995 | 0.972 |
| Random Forest | 0.984 | 0.974 | 0.995 | 0.998 | 0.980 |
| Hist. Gradient Boosting | 0.980 | 0.965 | 0.996 | 0.998 | 0.975 |

## Repository layout

```
data/raw/                     original UCI files (CC BY 4.0), see data/README.md
notebooks/occupancy_analysis.ipynb   the full analysis, with outputs saved
notebooks/cells.py            source of the notebook cells
notebooks/build_notebook.py   executes cells.py and writes the .ipynb with outputs
figures/                      every chart used in the report (generated)
results/                      metric tables as CSV (generated)
```

## How to run

Python 3.10+.

```bash
git clone https://github.com/noumxan/occupancy-ml.git
cd occupancy-ml
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cd notebooks
jupyter notebook occupancy_analysis.ipynb   # then Kernel > Restart & Run All
```

Or, without Jupyter, run `python build_notebook.py` from `notebooks/`. It runs every cell and regenerates the
notebook, `figures/` and `results/`. The run takes under a minute on a laptop. All randomness is fixed with `RANDOM_STATE = 42`.

Developed with Python 3.13, numpy 2.5, pandas 3.0, scikit-learn 1.9, matplotlib 3.11, seaborn 0.13, scipy 1.18.

## Method in brief

1. Combine the three files and sort them by time. Then split **chronologically**: train on 2-10 Feb, test on 11-18 Feb.
2. Run EDA on the training data only: class balance, daily schedule, distributions, outliers, Spearman correlation, Mann-Whitney tests.
3. Features: the four sensors, plus a 5-minute CO2 change and cyclical hour and weekend flags. HumidityRatio is dropped because it is redundant.
4. Compare a majority-class baseline, Logistic Regression, Random Forest and HistGradientBoosting.
5. Tune with `GridSearchCV` and `TimeSeriesSplit(3)`, scoring on F1. Five folds were rejected because one fold was weekend-only and had no positives.
6. Select the final model by CV score, never by the test score. Evaluate on the test week with confusion matrices, ROC and permutation importance.
7. Further experiments: feature-set ablation (including a model without the Light sensor), decision-threshold tuning, and error analysis.

## Generative AI declaration

The code was generated with Claude (Anthropic) under the author's direction. The author reviewed, ran and checked it.
See Section 1.3 of the report for the full declaration.

## Data citation

Candanedo, L. (2016) *Occupancy Detection* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5X01N
