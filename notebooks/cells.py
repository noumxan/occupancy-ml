# Cell definitions for occupancy_analysis.ipynb.
# Each entry is ("md", text) or ("code", source). build_notebook.py executes the
# code cells in order and writes the notebook with outputs embedded.


# CMP6202 - Artificial Intelligence and Machine Learning
# Generative AI Attribution
#
# Claude (Anthropic) was used to generate and develop the Python
# implementation, including data exploration, preprocessing,
# feature engineering, model training, tuning and evaluation.
#
# The implementation and its results were reviewed and checked
# by the author. Methodological corrections and limitations
# are discussed in Sections 4-6 of the accompanying report.
#
# See Section 1.3 of the report for the full AI declaration.

CELLS = [
("md", """# Room Occupancy Detection from Environmental Sensors
**CMP6202 Artificial Intelligence and Machine Learning - Individual Coursework (D2)**

Supervised **binary classification**: predict whether an office room is occupied (`Occupancy` = 1) from
temperature, humidity, light and CO2 readings.

Dataset: *Occupancy Detection* (Candanedo and Feldheim, 2016), UCI Machine Learning Repository, CC BY 4.0.

Run top to bottom (Kernel > Restart & Run All). Every random process uses `RANDOM_STATE = 42`.

> **Generative AI declaration:** the code in this notebook was generated with Claude (Anthropic) and
> reviewed, run and checked by the author. See Section 1.3 of the report."""),

("md", "## 0. Setup"),
("code", """import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from sklearn.model_selection import (train_test_split, TimeSeriesSplit, StratifiedKFold,
                                     GridSearchCV, cross_validate)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, matthews_corrcoef, confusion_matrix,
                             ConfusionMatrixDisplay, RocCurveDisplay)

RANDOM_STATE = 42
DATA_DIR = Path("../data")
FIG_DIR = Path("../figures"); FIG_DIR.mkdir(exist_ok=True)
RES_DIR = Path("../results"); RES_DIR.mkdir(exist_ok=True)

# Fixed, colour-blind-checked categorical palette (same order everywhere)
BLUE, ORANGE, AQUA, YELLOW, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#9a9a9a"
CLASS_COLOURS = {0: BLUE, 1: ORANGE}
CLASS_NAMES = {0: "Unoccupied", 1: "Occupied"}
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "axes.titleweight": "bold",
                     "font.size": 10})

def save(fig, name):
    \"\"\"Save a figure for the report (PNG, 200 dpi).\"\"\"
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200, bbox_inches="tight")"""),

("md", """## 1. Load and combine the data
UCI ships three files recorded in the same room. They are concatenated and sorted by timestamp so the
full 2-18 February 2015 timeline can be analysed and split chronologically."""),
("code", """files = {"datatest": "Feb 2-4", "datatraining": "Feb 4-10", "datatest2": "Feb 11-18"}
frames = []
for f in files:
    d = pd.read_csv(DATA_DIR / "raw" / f"{f}.txt")   # first unnamed column is a row id
    d["source_file"] = f
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values("date").reset_index(drop=True)

print("Shape:", df.shape)
print("Period:", df["date"].min(), "->", df["date"].max())
print(df.groupby("source_file", sort=False)["date"].agg(["min", "max", "count"]))
df.head()"""),

("code", """# Data types and basic quality checks
print(df.dtypes, "\\n")
print("Missing values per column:\\n", df.isna().sum(), "\\n")
print("Duplicate timestamps:", df["date"].duplicated().sum())
print("Fully duplicated sensor rows (ignoring time):",
      df.drop(columns=["date", "source_file"]).duplicated().sum())

# Sampling regularity: readings should be ~1 minute apart
gaps = df["date"].diff().dt.total_seconds().div(60)
print("\\nMinutes between readings:\\n", gaps.describe().round(2))
print("Gaps > 5 minutes:\\n", df.loc[gaps > 5, "date"].to_frame().assign(gap_min=gaps[gaps > 5]))"""),

("code", """df.describe().T.round(3)"""),

("md", """## 2. Train/test split (done BEFORE detailed EDA to avoid leakage)
The readings are a **time series**: consecutive minutes are almost identical. A random split would put
near-duplicate neighbours of every test row into the training set, so test scores would be optimistic.

**Chosen split - chronological hold-out:** train on 2-10 Feb, test on the unseen *following week* 11-18 Feb.
This mirrors deployment (train on the past, predict the future). A random stratified 80/20 split is also
built, only to measure how much it overstates performance (Section 7)."""),
("code", """SPLIT_TIME = pd.Timestamp("2015-02-11")
train_df = df[df["date"] < SPLIT_TIME].copy()
test_df = df[df["date"] >= SPLIT_TIME].copy()

summary = pd.DataFrame({
    "rows": [len(train_df), len(test_df)],
    "share": [len(train_df) / len(df), len(test_df) / len(df)],
    "occupied_rate": [train_df["Occupancy"].mean(), test_df["Occupancy"].mean()],
    "from": [train_df["date"].min(), test_df["date"].min()],
    "to": [train_df["date"].max(), test_df["date"].max()],
}, index=["train", "test"])
summary.round(3)"""),

("md", "## 3. Exploratory Data Analysis (training data only)"),
("md", """**EDA questions**
- Q1. How imbalanced is the target, and does occupancy follow a daily/weekly schedule?
- Q2. Which sensors separate occupied from unoccupied periods, and are there outliers?
- Q3. Are the features redundant (multicollinearity), and could any feature be a proxy that will not generalise?"""),

("code", """# Q1a - class balance
counts = train_df["Occupancy"].value_counts().sort_index()
print((counts / counts.sum()).round(3).rename(index=CLASS_NAMES))

fig, ax = plt.subplots(figsize=(5, 3))
ax.bar([CLASS_NAMES[i] for i in counts.index], counts.values,
       color=[CLASS_COLOURS[i] for i in counts.index], width=0.55)
for i, v in enumerate(counts.values):
    ax.text(i, v + 80, f"{v:,} ({v / counts.sum():.0%})", ha="center")
ax.set_title("Class balance - training set"); ax.set_ylabel("Number of 1-minute readings")
ax.set_ylim(0, counts.max() * 1.15); ax.grid(axis="x")
save(fig, "fig1_class_balance"); plt.show()"""),

("code", """# Q1b - sensor readings over time with occupied periods shaded
fig, axes = plt.subplots(4, 1, figsize=(10, 7), sharex=True)
for ax, col in zip(axes, ["Light", "CO2", "Temperature", "Humidity"]):
    ax.plot(train_df["date"], train_df[col], color=BLUE, lw=0.8)
    ymin, ymax = train_df[col].min(), train_df[col].max()
    ax.fill_between(train_df["date"], ymin, ymax, where=train_df["Occupancy"] == 1,
                    color=ORANGE, alpha=0.25, step="mid", label="Occupied")
    ax.set_ylabel(col)
axes[0].legend(loc="upper right")
axes[0].set_title("Training-period sensor readings (orange = room occupied)")
fig.autofmt_xdate()
save(fig, "fig2_timeseries"); plt.show()"""),

("code", """# Q1c - occupancy rate by hour of day and weekday vs weekend
tmp = train_df.assign(hour=train_df["date"].dt.hour,
                      day=train_df["date"].dt.day_name().str[:3])
pivot = tmp.pivot_table(index="day", columns="hour", values="Occupancy", aggfunc="mean")
order = [d for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"] if d in pivot.index]
fig, ax = plt.subplots(figsize=(10, 3))
sns.heatmap(pivot.loc[order], cmap="Blues", vmin=0, vmax=1, ax=ax,
            cbar_kws={"label": "Share of minutes occupied"})
ax.set_facecolor("#d9d9d9"); ax.grid(False)   # grey = no readings recorded (gap between UCI files)
ax.set_title("Occupancy rate by day and hour (training set; grey = no data recorded)"); ax.set_xlabel("Hour of day"); ax.set_ylabel("")
save(fig, "fig3_hour_day_heatmap"); plt.show()
print("Weekend occupancy rate:", tmp[tmp["date"].dt.dayofweek >= 5]["Occupancy"].mean())"""),

("code", """# Q2 - distribution of each sensor by class
SENSORS = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
fig, axes = plt.subplots(1, 5, figsize=(13, 3.2))
for ax, col in zip(axes, SENSORS):
    sns.boxplot(data=train_df, x="Occupancy", y=col, ax=ax, palette=[BLUE, ORANGE],
                width=0.5, fliersize=1.5)
    ax.set_xticklabels(["Unocc.", "Occ."]); ax.set_xlabel(""); ax.set_title(col)
    ax.set_ylabel("")
fig.suptitle("Sensor distributions by class (training set)", fontweight="bold", y=1.03)
fig.tight_layout(); save(fig, "fig4_boxplots"); plt.show()

print(train_df.groupby("Occupancy")[SENSORS].median().round(4).rename(index=CLASS_NAMES))"""),

("code", """# Q2b - outlier check (IQR rule) - are 'outliers' errors or real events?
def iqr_outliers(s):
    q1, q3 = s.quantile([0.25, 0.75]); iqr = q3 - q1
    return ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr))

out = pd.DataFrame({c: [iqr_outliers(train_df[c]).sum(),
                        train_df.loc[iqr_outliers(train_df[c]), "Occupancy"].mean()]
                    for c in SENSORS}, index=["n_outliers", "occupied_rate_among_outliers"]).T
print(out.round(3))

# Light readings far above normal office lighting (~400-700 lux) while EMPTY = direct sunlight
sun = train_df[(train_df["Light"] > 800)]
print("\\nReadings with Light > 800 lux:", len(sun),
      "| occupied share:", round(sun["Occupancy"].mean(), 3))
print("Light > 0 while unoccupied (daylight):",
      round((train_df.query("Occupancy == 0")["Light"] > 50).mean(), 3))"""),

("code", """# Q3 - correlation (Spearman, robust to skew) on training data
corr = train_df[SENSORS + ["Occupancy"]].corr(method="spearman")
fig, ax = plt.subplots(figsize=(5.5, 4.5))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, center=0, ax=ax,
            cbar_kws={"label": "Spearman rho"})
ax.grid(False); ax.set_title("Spearman correlation (training set)")
save(fig, "fig5_correlation"); plt.show()"""),

("code", """# Statistical check: are class differences significant? (Mann-Whitney U, non-parametric)
from scipy.stats import mannwhitneyu
rows = []
for c in SENSORS:
    a = train_df.loc[train_df.Occupancy == 1, c]; b = train_df.loc[train_df.Occupancy == 0, c]
    u, p = mannwhitneyu(a, b)
    rows.append([c, p, u / (len(a) * len(b))])   # U/(n1*n2) = common-language effect size
pd.DataFrame(rows, columns=["feature", "p_value", "P(occ > unocc)"]).set_index("feature").round(4)"""),

("md", """**EDA conclusions** (detailed in report 2.4)
- ~21% of training minutes are occupied: imbalanced, so accuracy alone is misleading (79% by always predicting 'empty').
- Occupancy follows working hours on weekdays; weekends are empty.
- Light and CO2 separate the classes most strongly; Light is near-binary (lamps on/off) but polluted by daylight.
- HumidityRatio is a physical function of Temperature and Humidity (rho ~0.9 with Humidity) - redundant.
- No missing values, no duplicated timestamps; 'outliers' are real events (sunlight, crowded meetings), so kept.
- Temporal autocorrelation means random splitting / shuffled CV would leak information."""),

("md", """## 4. Pre-processing and feature engineering
- **No imputation** needed (zero nulls) and outliers kept (genuine events).
- **Drop `HumidityRatio`** in the main feature set (derived, redundant).
- **Time features**: `hour` (cyclical sin/cos so 23:00 and 00:00 are close) and `is_weekend`.
- **CO2 rate of change** (`CO2_diff`, ppm per reading over 5 min): rising CO2 signals people arriving, falling
  signals leaving. Computed within each original file so no value crosses a recording gap or the train/test boundary.
- **Scaling** (StandardScaler) for Logistic Regression only, fitted inside a Pipeline on training folds only."""),
("code", """def add_features(d):
    d = d.copy()
    h = d["date"].dt.hour + d["date"].dt.minute / 60
    d["hour_sin"] = np.sin(2 * np.pi * h / 24)
    d["hour_cos"] = np.cos(2 * np.pi * h / 24)
    d["is_weekend"] = (d["date"].dt.dayofweek >= 5).astype(int)
    # Backward-looking only (uses past readings) -> usable in real time, no look-ahead leakage
    d["CO2_diff"] = d.groupby("source_file")["CO2"].diff(5).fillna(0)
    return d

train_fe, test_fe = add_features(train_df), add_features(test_df)

FEATURE_SETS = {
    "sensors":       ["Temperature", "Humidity", "Light", "CO2"],
    "engineered":    ["Temperature", "Humidity", "Light", "CO2", "CO2_diff",
                      "hour_sin", "hour_cos", "is_weekend"],
    "no_light":      ["Temperature", "Humidity", "CO2", "CO2_diff",
                      "hour_sin", "hour_cos", "is_weekend"],
}
FEATURES = FEATURE_SETS["engineered"]
X_train, y_train = train_fe[FEATURES], train_fe["Occupancy"]
X_test, y_test = test_fe[FEATURES], test_fe["Occupancy"]
print(X_train.shape, X_test.shape)
X_train.describe().T.round(3)"""),

("md", """## 5. Models, metrics and validation strategy
| Model | Why |
|---|---|
| Dummy (majority class) | Baseline every model must beat |
| Logistic Regression | Linear, interpretable coefficients, fast; strong if classes are near-linearly separable (Light) |
| Random Forest | Non-linear, captures interactions (e.g. light *and* working hour), robust to outliers/scale |
| HistGradientBoosting | Boosted trees, usually strongest on tabular data, fast on 20k rows |

**Metrics** (positive class = Occupied): F1 (headline, balances false alarms and misses), precision, recall,
ROC-AUC (threshold-independent ranking), MCC (robust to imbalance) and accuracy for reference.

**Cross-validation:** `TimeSeriesSplit` - each fold trains on earlier data and validates on later
data, so tuning never sees the future. Class imbalance handled with `class_weight="balanced"`.

The number of folds was checked first: with 5 folds one validation fold covers only the weekend
(zero occupied minutes), so its F1 is 0 by definition and drags the mean down. 3 folds keeps occupied
periods in every fold."""),
("code", """# Diagnostic: how many occupied minutes fall in each validation fold?
for k in [5, 3]:
    print(f"TimeSeriesSplit(n_splits={k})")
    for i, (tr, va) in enumerate(TimeSeriesSplit(n_splits=k).split(X_train), 1):
        v = train_fe.iloc[va]
        print(f"  fold {i}: {v.date.min():%a %d %b %H:%M} -> {v.date.max():%a %d %b %H:%M}"
              f" | rows={len(v):,} | occupied={int(v.Occupancy.sum()):,}")"""),
("code", """tscv = TimeSeriesSplit(n_splits=3)
SCORING = {"f1": "f1", "precision": "precision", "recall": "recall",
           "roc_auc": "roc_auc", "accuracy": "accuracy"}

def evaluate(model, X, y):
    \"\"\"Return a dict of test metrics for a fitted classifier.\"\"\"
    pred = model.predict(X)
    proba = model.predict_proba(X)[:, 1]
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba), "mcc": matthews_corrcoef(y, pred)}

base_models = {
    "Dummy": DummyClassifier(strategy="most_frequent"),
    "LogReg": Pipeline([("scale", StandardScaler()),
                        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))]),
    "RandomForest": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
    "HistGB": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
}"""),

("md", "## 6. Baseline models (default hyperparameters) - performance on seen data"),
("code", """rows = []
for name, m in base_models.items():
    cv = cross_validate(m, X_train, y_train, cv=tscv, scoring=SCORING, return_train_score=True)
    m.fit(X_train, y_train)
    tr = evaluate(m, X_train, y_train)
    rows.append({"model": name, "train_f1": tr["f1"], "train_acc": tr["accuracy"],
                 "cv_f1_mean": cv["test_f1"].mean(), "cv_f1_std": cv["test_f1"].std(),
                 "cv_auc_mean": cv["test_roc_auc"].mean(), "cv_acc_mean": cv["test_accuracy"].mean()})
baseline_seen = pd.DataFrame(rows).set_index("model")
baseline_seen.to_csv(RES_DIR / "baseline_seen.csv")
baseline_seen.round(3)"""),

("code", """# Default parameters actually used (for the report)
for n in ["LogReg", "RandomForest", "HistGB"]:
    p = base_models[n].get_params()
    keys = [k for k in p if any(s in k for s in ["C", "penalty", "n_estimators", "max_depth",
            "min_samples_leaf", "max_features", "learning_rate", "max_iter", "max_leaf_nodes"])
            and not k.endswith("__memory")]
    print(n, {k: p[k] for k in keys})"""),

("md", "## 7. Why the split matters - random vs chronological evaluation"),
("code", """# Same Random Forest evaluated two ways. Random split = rows shuffled across all 17 days.
full_fe = add_features(df)
Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(full_fe[FEATURES], full_fe["Occupancy"], test_size=0.2,
                                              stratify=full_fe["Occupancy"], random_state=RANDOM_STATE)
rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
rand_score = evaluate(rf.fit(Xr_tr, yr_tr), Xr_te, yr_te)
chrono_score = evaluate(RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1)
                        .fit(X_train, y_train), X_test, y_test)

# Same comparison for cross-validation used in tuning
skf = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
cv_shuffled = cross_validate(rf, X_train, y_train, cv=skf, scoring="f1")["test_score"].mean()
cv_time = cross_validate(rf, X_train, y_train, cv=tscv, scoring="f1")["test_score"].mean()

split_cmp = pd.DataFrame({"random 80/20 split": rand_score, "chronological split": chrono_score}).T
split_cmp["CV F1 (shuffled K-fold vs TimeSeriesSplit)"] = [cv_shuffled, cv_time]
split_cmp.to_csv(RES_DIR / "split_comparison.csv")
split_cmp.round(4)"""),

("md", """## 8. Hyperparameter tuning (GridSearchCV + TimeSeriesSplit, refit on F1)"""),
("code", """grids = {
    "LogReg": (Pipeline([("scale", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE))]),
               {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]}),
    "RandomForest": (RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
                     {"n_estimators": [200], "max_depth": [4, 8, None],
                      "min_samples_leaf": [1, 10, 50], "class_weight": [None, "balanced"]}),
    "HistGB": (HistGradientBoostingClassifier(random_state=RANDOM_STATE),
               {"learning_rate": [0.03, 0.1], "max_depth": [3, None],
                "min_samples_leaf": [20, 100], "class_weight": [None, "balanced"]}),
}
tuned, tune_rows = {}, []
for name, (est, grid) in grids.items():
    gs = GridSearchCV(est, grid, cv=tscv, scoring="f1", n_jobs=-1)
    gs.fit(X_train, y_train)
    tuned[name] = gs.best_estimator_
    tune_rows.append({"model": name, "best_params": gs.best_params_,
                      "cv_f1_default": baseline_seen.loc[name, "cv_f1_mean"],
                      "cv_f1_tuned": gs.best_score_,
                      "cv_f1_tuned_std": gs.cv_results_["std_test_score"][gs.best_index_],
                      "train_f1_tuned": f1_score(y_train, gs.predict(X_train)),
                      "n_settings": len(gs.cv_results_["params"])})
tuning = pd.DataFrame(tune_rows).set_index("model")
tuning.to_csv(RES_DIR / "tuning.csv")
pd.set_option("display.max_colwidth", 120)
tuning"""),

("md", "## 9. Final evaluation on the unseen test week (11-18 Feb)"),
("code", """final = {"Dummy": base_models["Dummy"]}
final.update(tuned)
test_results = pd.DataFrame({n: evaluate(m, X_test, y_test) for n, m in final.items()}).T
test_results.to_csv(RES_DIR / "test_results.csv")
test_results.round(4)"""),

("code", """# Model comparison chart (F1, recall, precision, MCC) - one colour per metric, fixed order
metrics = ["f1", "precision", "recall", "mcc"]
plot_df = test_results.loc[["LogReg", "RandomForest", "HistGB"], metrics]
fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(plot_df)); w = 0.2
for i, (m, c) in enumerate(zip(metrics, [BLUE, ORANGE, AQUA, YELLOW])):
    bars = ax.bar(x + (i - 1.5) * w, plot_df[m], w * 0.92, color=c, label=m.upper() if m == "mcc" else m.capitalize())
ax.set_xticks(x, ["Logistic Regression", "Random Forest", "Hist. Gradient Boosting"])
ax.set_ylim(0.8, 1.0); ax.set_ylabel("Score on test week"); ax.grid(axis="x")
ax.set_title("Tuned models on the unseen test week (y-axis starts at 0.8)")
ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
save(fig, "fig6_model_comparison"); plt.show()"""),

("code", """fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
for ax, n in zip(axes, ["LogReg", "RandomForest", "HistGB"]):
    ConfusionMatrixDisplay.from_estimator(final[n], X_test, y_test, display_labels=["Unocc.", "Occ."],
                                          cmap="Blues", colorbar=False, ax=ax, values_format=",")
    ax.set_title(n); ax.grid(False)
fig.suptitle("Confusion matrices - test week", fontweight="bold", y=1.03)
fig.tight_layout(); save(fig, "fig7_confusion_matrices"); plt.show()

fig, ax = plt.subplots(figsize=(5.5, 4))
for n, c in zip(["LogReg", "RandomForest", "HistGB"], [BLUE, ORANGE, AQUA]):
    RocCurveDisplay.from_estimator(final[n], X_test, y_test, ax=ax, name=n, curve_kwargs={"color": c, "lw": 2})
ax.plot([0, 1], [0, 1], ls="--", color=GREY, lw=1)
ax.set_xlim(-0.002, 0.1); ax.set_ylim(0.8, 1.005)   # zoom: all curves hug the top-left corner
ax.legend(loc="lower right"); ax.set_title("ROC curves - test week (zoomed to FPR <= 0.1)"); save(fig, "fig8_roc"); plt.show()"""),

("md", "## 10. Interpretation - which features drive predictions?"),
("code", """# Permutation importance on TEST data (model-agnostic, measured on unseen data)
imp_rows = {}
for n in ["LogReg", "RandomForest", "HistGB"]:
    r = permutation_importance(final[n], X_test, y_test, scoring="f1", n_repeats=10,
                               random_state=RANDOM_STATE, n_jobs=-1)
    imp_rows[n] = r.importances_mean
imp = pd.DataFrame(imp_rows, index=FEATURES).sort_values("RandomForest")
imp.to_csv(RES_DIR / "permutation_importance.csv")

fig, ax = plt.subplots(figsize=(7, 4))
y = np.arange(len(imp)); h = 0.26
for i, (n, c) in enumerate(zip(["LogReg", "RandomForest", "HistGB"], [BLUE, ORANGE, AQUA])):
    ax.barh(y + (i - 1) * h, imp[n], h * 0.9, color=c, label=n)
ax.set_yticks(y, imp.index); ax.set_xlabel("Drop in test F1 when feature is shuffled")
ax.set_title("Permutation importance (test week)"); ax.legend(frameon=False); ax.grid(axis="y")
save(fig, "fig9_importance"); plt.show()

coefs = pd.Series(final["LogReg"].named_steps["clf"].coef_[0], index=FEATURES).sort_values()
print("Logistic Regression standardised coefficients:\\n", coefs.round(3))"""),

("md", """## 11. Further improvement experiments
1. **Feature-set ablation:** raw sensors only vs engineered vs *no Light* (Light can fail in daylight
   or be a proxy for 'lamps on' rather than people).
2. **Decision-threshold tuning** for the CV-selected model, chosen on the last CV fold of the TRAINING data (never the test set)."""),
("code", """abl_rows = []
for fs_name, cols in FEATURE_SETS.items():
    for n in ["LogReg", "RandomForest", "HistGB"]:
        m = grids[n][0].set_params(**{k: v for k, v in tuning.loc[n, "best_params"].items()})
        m.fit(train_fe[cols], y_train)
        r = evaluate(m, test_fe[cols], y_test)
        abl_rows.append({"feature_set": fs_name, "model": n, "f1": r["f1"], "recall": r["recall"],
                         "precision": r["precision"], "roc_auc": r["roc_auc"]})
ablation = pd.DataFrame(abl_rows)
ablation.to_csv(RES_DIR / "ablation.csv", index=False)
ablation.pivot(index="model", columns="feature_set", values="f1")[list(FEATURE_SETS)].round(4)"""),

("code", """piv = ablation.pivot(index="feature_set", columns="model", values="f1").loc[list(FEATURE_SETS)]
fig, ax = plt.subplots(figsize=(7, 3.4))
x = np.arange(len(piv)); w = 0.26
for i, (n, c) in enumerate(zip(["LogReg", "RandomForest", "HistGB"], [BLUE, ORANGE, AQUA])):
    ax.bar(x + (i - 1) * w, piv[n], w * 0.92, color=c, label=n)
ax.set_xticks(x, ["4 raw sensors", "+ engineered (CO2 trend, time)", "engineered, no Light"])
ax.set_ylabel("Test F1"); ax.set_ylim(0.5, 1.0); ax.grid(axis="x")
ax.set_title("Feature-set ablation (y-axis starts at 0.5)")
ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
save(fig, "fig10_ablation"); plt.show()"""),

("code", """# Final model is selected on CROSS-VALIDATION F1 (training data), never on the test set.
best_name = tuning["cv_f1_tuned"].idxmax()
print("Model selected by CV F1:", best_name,
      f"(CV F1 {tuning.loc[best_name, 'cv_f1_tuned']:.4f} +/- {tuning.loc[best_name, 'cv_f1_tuned_std']:.4f})")

# Threshold tuning for that model on held-out LATER training data (last 20% of train period)
cut = int(len(X_train) * 0.8)
m = grids[best_name][0].set_params(**tuning.loc[best_name, "best_params"])
m.fit(X_train.iloc[:cut], y_train.iloc[:cut])
val_proba = m.predict_proba(X_train.iloc[cut:])[:, 1]
ths = np.round(np.arange(0.1, 0.91, 0.05), 2)
val_f1 = [f1_score(y_train.iloc[cut:], val_proba >= t) for t in ths]
best_t = ths[int(np.argmax(val_f1))]
print("Threshold chosen on validation:", best_t)

test_proba = final[best_name].predict_proba(X_test)[:, 1]
thr = pd.DataFrame({
    "default 0.50": [f1_score(y_test, test_proba >= 0.5), precision_score(y_test, test_proba >= 0.5),
                     recall_score(y_test, test_proba >= 0.5)],
    f"tuned {best_t:.2f}": [f1_score(y_test, test_proba >= best_t), precision_score(y_test, test_proba >= best_t),
                            recall_score(y_test, test_proba >= best_t)]},
    index=["f1", "precision", "recall"]).T
thr.to_csv(RES_DIR / "threshold.csv")
thr.round(4)"""),

("code", """# Error analysis: when does the best model get it wrong?
err = test_fe.assign(pred=final[best_name].predict(X_test))
err["error"] = np.where(err.pred == err.Occupancy, "correct",
                        np.where(err.pred == 1, "false positive", "false negative"))
print(err["error"].value_counts())
print("\\nErrors by hour of day:")
print(err[err.error != "correct"].groupby([err["date"].dt.hour, "error"]).size().unstack(fill_value=0))
print("\\nMedian sensors for each outcome:")
print(err.groupby("error")[["Light", "CO2", "CO2_diff"]].median().round(1))"""),

("md", """## 12. Summary
See `results/` for all metric tables and `figures/` for every chart used in the report.
Final model, hyperparameters and test scores are printed above (Sections 8-11)."""),
]
