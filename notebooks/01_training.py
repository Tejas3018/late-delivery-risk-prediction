# %% [markdown]
# # Late-Delivery Risk Prediction — Training Notebook
#
# **Goal:** predict, *at order/dispatch time*, (1) the probability an order will be delivered late and
# (2) the expected delay in days (p50 / p90), using **only information available before shipment**.
#
# | Section | What happens |
# |---|---|
# | 0 | Environment setup (works on Google Colab *and* locally) |
# | 1 | Dataset fetch (kagglehub) + audit |
# | 2 | Cleaning: encoding normalization, fraud/cancel exclusion, explicit column policy (leakage / PII / IDs) |
# | 3 | Feature module (shipped inside the model bundle) + chronological split + leakage review |
# | 4 | Baselines: majority, shipping-mode rule, logistic regression, decision tree |
# | 5 | XGBoost classifier (late risk) |
# | 6 | XGBoost quantile regressor (delay days p50 / p90) |
# | 7 | SHAP explanations |
# | 8 | Threshold selection + business simulation (on **validation**) |
# | 9 | Final, one-time evaluation on the **test** set |
# | 10 | Export versioned `model-bundle/` + reload smoke test (+ download on Colab) |
#
# Evaluation metrics were fixed *before* training (see `PROJECT_DOCUMENT.md`): ROC-AUC, F1, recall on late
# orders, MAE + pinball loss for delay days, and the business metric *late deliveries avoided vs. upgrade cost*.

# %% [markdown]
# ## 0. Environment setup
# On Colab this installs pinned versions of `scikit-learn` and `xgboost` so the exported bundle loads with the
# exact same versions in the FastAPI service (`api/requirements.txt` pins the same versions).

# %%
import subprocess
import sys

IN_COLAB = "google.colab" in sys.modules
PINNED = ["scikit-learn==1.7.2", "xgboost==3.1.3"]
if IN_COLAB:
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", *PINNED, "shap", "ftfy", "kagglehub"],
        check=True,
    )
print("Running on Colab" if IN_COLAB else "Running locally")

# %%
import importlib
import json
import platform
import shutil
import unicodedata
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from ftfy import fix_text
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_pinball_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 160)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
BUNDLE_VERSION = "1.0.0"

if IN_COLAB:
    ROOT = Path("/content/late_delivery")
else:
    ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
DATA_DIR = ROOT / "data"
BUNDLE_DIR = ROOT / "model-bundle"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
for d in (DATA_DIR, BUNDLE_DIR, FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)


def save_fig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=120, bbox_inches="tight")
    plt.show()


print("ROOT:", ROOT)
print("python", platform.python_version(), "| sklearn", sklearn.__version__, "| xgboost", xgb.__version__,
      "| pandas", pd.__version__, "| numpy", np.__version__)

# %% [markdown]
# ## 1. Dataset fetch + audit
# Uses a local copy in `data/` if present, otherwise downloads the public Kaggle dataset with `kagglehub`
# (no API token is required for this public dataset).

# %%
CSV_NAME = "DataCoSupplyChainDataset.csv"
DESC_NAME = "DescriptionDataCoSupplyChain.csv"
KAGGLE_SLUG = "shashwatwork/dataco-smart-supply-chain-for-big-data-analysis"


def locate_dataset() -> Path:
    if (DATA_DIR / CSV_NAME).exists():
        return DATA_DIR
    import kagglehub

    return Path(kagglehub.dataset_download(KAGGLE_SLUG))


SRC_DIR = locate_dataset()
raw = pd.read_csv(SRC_DIR / CSV_NAME, encoding="latin-1")
desc = pd.read_csv(SRC_DIR / DESC_NAME, encoding="latin-1")
print("source:", SRC_DIR)
print("raw shape:", raw.shape)
desc

# %%
audit = pd.DataFrame({
    "dtype": raw.dtypes.astype(str),
    "nulls": raw.isna().sum(),
    "n_unique": raw.nunique(),
    "example": raw.iloc[0],
})
audit

# %%
for col in ["Order Status", "Delivery Status", "Shipping Mode", "Market", "Customer Segment", "Type"]:
    print(raw[col].value_counts().to_string(), "\n")

order_ts = pd.to_datetime(raw["order date (DateOrders)"])
print("order date range:", order_ts.min(), "->", order_ts.max())

# %% [markdown]
# **Key audit observations**
# * `Days for shipment (scheduled)` is a deterministic function of `Shipping Mode` (0 / 1 / 2 / 4 days).
# * Real shipping days are roughly uniform *within* each shipping mode, so shipping mode is expected to dominate
#   and leakage-free performance will be modest. Anything above ~0.95 ROC-AUC would indicate leakage.
# * Monthly order volume drops sharply from Oct-2017 (visible below) — relevant for the chronological split.
# * Same Day orders placed at/after 12:00 are always late (an implicit same-day cut-off). The order hour is known
#   at checkout, so this is a legitimate order-time signal, not leakage.

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
order_ts.dt.to_period("M").value_counts().sort_index().plot(ax=axes[0], marker="o")
axes[0].set_title("Order lines per month")
pd.crosstab(raw["Shipping Mode"], raw["Days for shipping (real)"]).plot(kind="bar", stacked=True, ax=axes[1])
axes[1].set_title("Real shipping days by shipping mode")
save_fig("01_audit_volume_and_real_days")
print(pd.crosstab(raw["Shipping Mode"], raw["Days for shipment (scheduled)"]))

# %% [markdown]
# ## 2. Cleaning
# ### 2.1 Encoding normalization
# The CSV is latin-1/cp1252 encoded. Every text column is passed through `ftfy.fix_text` (repairs mojibake),
# Unicode NFKC normalization and whitespace collapsing. Normalization runs on unique values only (fast).

# %%
def normalize_text(value):
    if not isinstance(value, str):
        return value
    value = unicodedata.normalize("NFKC", fix_text(value))
    return " ".join(value.split())


df = raw.copy()
changed = {}
for col in df.select_dtypes(include="object").columns:
    mapping = {u: normalize_text(u) for u in df[col].dropna().unique()}
    n_changed = sum(1 for k, v in mapping.items() if k != v)
    if n_changed:
        changed[col] = n_changed
        df[col] = df[col].map(mapping).where(df[col].notna(), None)
print("text values repaired per column:", changed or "none")

# %% [markdown]
# ### 2.2 Exclude fraud-flagged and cancelled orders
# These orders never ship normally (their `Delivery Status` is always *Shipping canceled*), so they are not part
# of the late-delivery population.

# %%
EXCLUDED_STATUSES = ["SUSPECTED_FRAUD", "CANCELED"]
excluded_mask = df["Order Status"].isin(EXCLUDED_STATUSES)
print(pd.crosstab(df.loc[excluded_mask, "Order Status"], df.loc[excluded_mask, "Delivery Status"]))
rows_raw = len(df)
df = df.loc[~excluded_mask].copy()
print(f"excluded {excluded_mask.sum():,} rows -> {len(df):,} remaining "
      f"(late rate {df['Late_delivery_risk'].mean():.3f})")

# %% [markdown]
# ### 2.3 Explicit column policy (leakage review)
# **Every** raw column is assigned to exactly one bucket. The cell asserts full coverage, so a new/renamed column
# can never slip into the features silently.

# %%
FEATURE_COLUMNS = {  # raw name -> model/API input name (all known at order time)
    "order date (DateOrders)": "order_date",
    "Shipping Mode": "shipping_mode",
    "Days for shipment (scheduled)": "days_for_shipment_scheduled",
    "Market": "market",
    "Order Region": "order_region",
    "Order Country": "order_country",
    "Order State": "order_state",
    "Customer Segment": "customer_segment",
    "Department Name": "department_name",
    "Category Name": "category_name",
    "Type": "payment_type",
    "Order Item Product Price": "product_price",
    "Order Item Quantity": "order_item_quantity",
    "Order Item Discount Rate": "order_item_discount_rate",
}
LEAKAGE_COLUMNS = [  # only known after shipment / delivery
    "Days for shipping (real)", "Delivery Status", "Late_delivery_risk",
    "shipping date (DateOrders)", "Order Status",
]
PII_COLUMNS = [
    "Customer Email", "Customer Password", "Customer Fname", "Customer Lname",
    "Customer Street", "Customer Zipcode",
]
ID_OR_HIGH_CARDINALITY = [
    "Customer Id", "Order Customer Id", "Order Id", "Order Item Id", "Order Item Cardprod Id",
    "Product Card Id", "Order City", "Product Name", "Product Image", "Customer City",
    "Customer State", "Latitude", "Longitude", "Order Zipcode",
]
REALIZED_FINANCIALS = [  # realized/post-hoc financial outcomes -> excluded conservatively
    "Benefit per order", "Order Profit Per Order", "Order Item Profit Ratio", "Sales per customer",
]
REDUNDANT_OR_CONSTANT = [  # duplicates of kept features, or no information
    "Category Id", "Product Category Id", "Department Id", "Product Price", "Sales",
    "Order Item Total", "Order Item Discount", "Customer Country", "Product Description", "Product Status",
]

buckets = [list(FEATURE_COLUMNS), LEAKAGE_COLUMNS, PII_COLUMNS, ID_OR_HIGH_CARDINALITY,
           REALIZED_FINANCIALS, REDUNDANT_OR_CONSTANT]
assigned = [c for b in buckets for c in b]
assert len(assigned) == len(set(assigned)), "a column is assigned to more than one bucket"
assert set(assigned) == set(raw.columns), (
    f"unassigned: {set(raw.columns) - set(assigned)} | unknown: {set(assigned) - set(raw.columns)}")
assert not set(FEATURE_COLUMNS) & set(LEAKAGE_COLUMNS + PII_COLUMNS)
print(f"column policy OK: {len(FEATURE_COLUMNS)} features, {len(LEAKAGE_COLUMNS)} leakage, "
      f"{len(PII_COLUMNS)} PII, {len(ID_OR_HIGH_CARDINALITY)} id/high-card, "
      f"{len(REALIZED_FINANCIALS)} realized financials, {len(REDUNDANT_OR_CONSTANT)} redundant/constant")

# %%
model_df = df[list(FEATURE_COLUMNS)].rename(columns=FEATURE_COLUMNS)
model_df["order_date"] = pd.to_datetime(model_df["order_date"])
# Labels (never used as inputs)
model_df["is_late"] = df["Late_delivery_risk"].astype(int).to_numpy()
model_df["real_days"] = df["Days for shipping (real)"].astype(int).to_numpy()
model_df["delay_days"] = (df["Days for shipping (real)"] - df["Days for shipment (scheduled)"]).to_numpy()
model_df["order_id"] = df["Order Id"].to_numpy()  # grouping/split checks only
model_df = model_df.sort_values("order_date", kind="stable").reset_index(drop=True)
assert (model_df["is_late"] == (model_df["delay_days"] > 0).astype(int)).all(), "label definition mismatch"
model_df.head()

# %% [markdown]
# ## 3. Feature module, chronological split, leakage review
# ### 3.1 Feature module
# Feature engineering lives in **`ldr_features.py`**, written into `model-bundle/` and imported from there.
# The fitted preprocessor references this module, so training and serving share *one* implementation.

# %%
FEATURES_SRC = '''"""Feature engineering for the late-delivery risk model.

Generated by notebooks/01_training.ipynb and shipped inside model-bundle/.
The fitted preprocessor (preprocessor.joblib) references `engineer_features`, so the FastAPI
service imports this exact file from the bundle directory -> no train/serve skew.
"""
from __future__ import annotations

import pandas as pd

SCHEDULED_DAYS_BY_MODE = {"Same Day": 0, "First Class": 1, "Second Class": 2, "Standard Class": 4}

CATEGORICAL_INPUTS = [
    "shipping_mode", "market", "order_region", "order_country", "order_state",
    "customer_segment", "department_name", "category_name", "payment_type",
]
NUMERIC_INPUTS = [
    "days_for_shipment_scheduled", "product_price", "order_item_quantity", "order_item_discount_rate",
]
DATETIME_INPUT = "order_date"
INPUT_COLUMNS = CATEGORICAL_INPUTS + NUMERIC_INPUTS + [DATETIME_INPUT]

CROSS_FEATURES = {
    "mode_x_market": ("shipping_mode", "market"),
    "mode_x_region": ("shipping_mode", "order_region"),
}
DATE_FEATURES = ["order_month", "order_weekday", "order_day", "order_hour", "is_weekend"]
CATEGORICAL_FEATURES = CATEGORICAL_INPUTS + list(CROSS_FEATURES)
NUMERIC_FEATURES = NUMERIC_INPUTS + ["gross_sales"] + DATE_FEATURES

GROUP_LABELS = {
    "shipping_mode": "Shipping mode",
    "market": "Market",
    "order_region": "Order region",
    "order_country": "Destination country",
    "order_state": "Destination state",
    "customer_segment": "Customer segment",
    "department_name": "Department",
    "category_name": "Product category",
    "payment_type": "Payment type",
    "mode_x_market": "Shipping mode x market",
    "mode_x_region": "Shipping mode x region",
    "days_for_shipment_scheduled": "Scheduled shipping days",
    "product_price": "Product price",
    "order_item_quantity": "Quantity",
    "order_item_discount_rate": "Discount rate",
    "gross_sales": "Gross sales (price x qty)",
    "order_month": "Order month",
    "order_weekday": "Order weekday",
    "order_day": "Order day of month",
    "order_hour": "Order hour",
    "is_weekend": "Weekend order",
}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Raw order-time inputs -> model features (categoricals as str, numerics as float)."""
    missing = [c for c in INPUT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing input columns: {missing}")
    out = pd.DataFrame(index=df.index)
    for col in CATEGORICAL_INPUTS:
        out[col] = df[col].astype(str).str.strip()
    for col in NUMERIC_INPUTS:
        out[col] = pd.to_numeric(df[col]).astype(float)
    ts = pd.to_datetime(df[DATETIME_INPUT])
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_localize(None)
    out["gross_sales"] = out["product_price"] * out["order_item_quantity"]
    out["order_month"] = ts.dt.month.astype(float)
    out["order_weekday"] = ts.dt.weekday.astype(float)
    out["order_day"] = ts.dt.day.astype(float)
    out["order_hour"] = ts.dt.hour.astype(float)
    out["is_weekend"] = (ts.dt.weekday >= 5).astype(float)
    for name, (a, b) in CROSS_FEATURES.items():
        out[name] = out[a] + " | " + out[b]
    return out[CATEGORICAL_FEATURES + NUMERIC_FEATURES]


def feature_group(transformed_name: str) -> str:
    """Map a one-hot / numeric model column back to the feature group it came from."""
    if transformed_name in NUMERIC_FEATURES:
        return transformed_name
    matches = [c for c in CATEGORICAL_FEATURES if transformed_name.startswith(c + "_")]
    if not matches:
        raise KeyError(transformed_name)
    return max(matches, key=len)


def safe_feature_name(name: str) -> str:
    """XGBoost forbids '[', ']' and '<' in feature names."""
    return name.replace("[", "(").replace("]", ")").replace("<", "lt")
'''

(BUNDLE_DIR / "ldr_features.py").write_text(FEATURES_SRC, encoding="utf-8")
sys.dont_write_bytecode = True  # keep __pycache__ out of the bundle
if str(BUNDLE_DIR) not in sys.path:
    sys.path.insert(0, str(BUNDLE_DIR))
import ldr_features  # noqa: E402

ldr_features = importlib.reload(ldr_features)
INPUT_COLUMNS = ldr_features.INPUT_COLUMNS
print("inputs:", INPUT_COLUMNS)
ldr_features.engineer_features(model_df.head(3))

# %% [markdown]
# ### 3.2 Chronological split (70 / 15 / 15)
# Never random: a random split lets the model see the future and inflates metrics. Cut-offs are timestamps,
# so all line items of an order land in the same split.

# %%
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15
dates = model_df["order_date"]
cut_val = dates.iloc[int(len(model_df) * TRAIN_FRAC)]
cut_test = dates.iloc[int(len(model_df) * (TRAIN_FRAC + VAL_FRAC))]
train_df = model_df[dates < cut_val].reset_index(drop=True)
val_df = model_df[(dates >= cut_val) & (dates < cut_test)].reset_index(drop=True)
test_df = model_df[dates >= cut_test].reset_index(drop=True)

assert not set(train_df.order_id) & set(val_df.order_id)
assert not set(val_df.order_id) & set(test_df.order_id)
assert train_df.order_date.max() < val_df.order_date.min() <= val_df.order_date.max() < test_df.order_date.min()

split_summary = pd.DataFrame({
    name: {"start": part.order_date.min(), "end": part.order_date.max(), "rows": len(part),
           "orders": part.order_id.nunique(), "late_rate": round(part.is_late.mean(), 4)}
    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]
}).T
split_summary

# %%
X_train, X_val, X_test = (p[INPUT_COLUMNS] for p in (train_df, val_df, test_df))
y_train, y_val, y_test = (p["is_late"].to_numpy() for p in (train_df, val_df, test_df))
d_train, d_val, d_test = (p["delay_days"].to_numpy().astype(float) for p in (train_df, val_df, test_df))

fig, ax = plt.subplots(figsize=(14, 3.5))
for name, part, color in [("train", train_df, "tab:blue"), ("val", val_df, "tab:orange"), ("test", test_df, "tab:green")]:
    part.groupby(part.order_date.dt.to_period("M")).is_late.mean().plot(ax=ax, marker="o", color=color, label=name)
ax.set_title("Monthly late rate by split")
ax.legend()
save_fig("02_split_late_rate")

# %% [markdown]
# ### 3.3 Leakage review
# 1. No leakage / PII column may reach the feature matrix (asserted).
# 2. Single-feature ROC-AUC screen on the **training** split: any single feature with AUC > 0.90 is a red flag.

# %%
banned = set(LEAKAGE_COLUMNS + PII_COLUMNS) | {"is_late", "delay_days", "real_days", "order_id"}
assert not banned & set(INPUT_COLUMNS), "leakage column in inputs!"

eng_train = ldr_features.engineer_features(X_train)
screen = {}
for col in eng_train.columns:
    if col in ldr_features.CATEGORICAL_FEATURES:
        enc = eng_train[col].map(pd.Series(y_train, index=eng_train.index).groupby(eng_train[col]).mean())
        score = roc_auc_score(y_train, enc)
    else:
        score = roc_auc_score(y_train, eng_train[col])
    screen[col] = max(score, 1 - score)
screen = pd.Series(screen).sort_values(ascending=False).round(4)
assert screen.max() < 0.90, f"suspiciously predictive single feature: {screen.idxmax()}"
screen.to_frame("single_feature_auc (train, in-sample)")

# %% [markdown]
# ## 4. Preprocessor + baselines
# The preprocessor = `engineer_features` + one-hot encoding with a frequency floor (rare categories pooled into
# an *infrequent* bucket; unseen categories at serving time map there too).

# %%
MIN_FREQUENCY = 50


def make_preprocessor(scale_numeric: bool = False) -> Pipeline:
    numeric = StandardScaler() if scale_numeric else "passthrough"
    encode = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=MIN_FREQUENCY,
                                  sparse_output=False), ldr_features.CATEGORICAL_FEATURES),
            ("num", numeric, ldr_features.NUMERIC_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("features", FunctionTransformer(ldr_features.engineer_features)), ("encode", encode)])


preprocessor = make_preprocessor().fit(X_train)
TRANSFORMED_NAMES = list(preprocessor.named_steps["encode"].get_feature_names_out())
MODEL_FEATURE_NAMES = [ldr_features.safe_feature_name(n) for n in TRANSFORMED_NAMES]
FEATURE_GROUPS = [ldr_features.feature_group(n) for n in TRANSFORMED_NAMES]
assert len(set(MODEL_FEATURE_NAMES)) == len(MODEL_FEATURE_NAMES)


def to_model_frame(X: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(preprocessor.transform(X), columns=MODEL_FEATURE_NAMES, index=X.index).astype(np.float32)


Xt_train, Xt_val, Xt_test = to_model_frame(X_train), to_model_frame(X_val), to_model_frame(X_test)
print("model matrix:", Xt_train.shape, "| groups:", pd.Series(FEATURE_GROUPS).value_counts().to_dict())

# %%
def clf_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba) if len(np.unique(proba)) > 1 else 0.5,
        "pr_auc": average_precision_score(y_true, proba),
        "f1": f1_score(y_true, pred, zero_division=0),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall_late": recall_score(y_true, pred, zero_division=0),
        "accuracy": accuracy_score(y_true, pred),
        "brier": brier_score_loss(y_true, proba),
        "threshold": threshold,
    }


baselines = {}
# (a) majority class: constant probability = train late rate
majority_p = float(y_train.mean())
baselines["majority"] = lambda X: np.full(len(X), majority_p)
# (b) shipping-mode rule: train late rate per mode
mode_rate = train_df.groupby("shipping_mode").is_late.mean()
baselines["shipping_mode_rule"] = lambda X: X["shipping_mode"].map(mode_rate).fillna(majority_p).to_numpy()
# (c) logistic regression (scaled numerics)
logreg = Pipeline([("prep", make_preprocessor(scale_numeric=True)),
                   ("model", LogisticRegression(max_iter=3000, C=0.5))]).fit(X_train, y_train)
baselines["logistic_regression"] = lambda X: logreg.predict_proba(X)[:, 1]
# (d) shallow decision tree
tree = DecisionTreeClassifier(max_depth=4, min_samples_leaf=200, random_state=RANDOM_STATE).fit(Xt_train, y_train)
baselines["decision_tree_d4"] = lambda X: tree.predict_proba(to_model_frame(X))[:, 1]

baseline_val = pd.DataFrame({name: clf_metrics(y_val, fn(X_val)) for name, fn in baselines.items()}).T
baseline_val.round(4)

# %% [markdown]
# ## 5. XGBoost classifier — late risk
# Small hyper-parameter search; early stopping and model selection use the **validation** split only.

# %%
SEARCH_SPACE = [
    dict(max_depth=3, learning_rate=0.05, min_child_weight=10),
    dict(max_depth=5, learning_rate=0.05, min_child_weight=10),
    dict(max_depth=7, learning_rate=0.03, min_child_weight=20),
    dict(max_depth=5, learning_rate=0.1, min_child_weight=5),
]
search_results, best_clf, best_auc = [], None, -1.0
for params in SEARCH_SPACE:
    model = xgb.XGBClassifier(
        n_estimators=2000, early_stopping_rounds=100, eval_metric="auc", tree_method="hist",
        subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=RANDOM_STATE, n_jobs=-1, **params,
    )
    model.fit(Xt_train, y_train, eval_set=[(Xt_val, y_val)], verbose=False)
    auc = roc_auc_score(y_val, model.predict_proba(Xt_val)[:, 1])
    search_results.append({**params, "best_iteration": model.best_iteration, "val_auc": round(auc, 4)})
    if auc > best_auc:
        best_clf, best_auc = model, auc
CLF_PARAMS = {k: v for k, v in best_clf.get_params().items()
              if k in ("max_depth", "learning_rate", "min_child_weight", "subsample", "colsample_bytree")}
pd.DataFrame(search_results)

# %%
p_val = best_clf.predict_proba(Xt_val)[:, 1]
val_compare = pd.concat([baseline_val, pd.DataFrame({"xgboost": clf_metrics(y_val, p_val)}).T])
val_compare.round(4)

# %%
fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
for name, fn in list(baselines.items())[1:]:
    p = fn(X_val)
    fpr, tpr, _ = roc_curve(y_val, p)
    axes[0].plot(fpr, tpr, label=f"{name} ({roc_auc_score(y_val, p):.3f})", alpha=0.7)
fpr, tpr, _ = roc_curve(y_val, p_val)
axes[0].plot(fpr, tpr, label=f"xgboost ({roc_auc_score(y_val, p_val):.3f})", lw=2.5, color="black")
axes[0].plot([0, 1], [0, 1], "--", color="grey")
axes[0].set(title="ROC (validation)", xlabel="FPR", ylabel="TPR")
axes[0].legend(fontsize=8)
prec, rec, _ = precision_recall_curve(y_val, p_val)
axes[1].plot(rec, prec, color="black")
axes[1].axhline(y_val.mean(), ls="--", color="grey", label="prevalence")
axes[1].set(title="Precision-recall (validation)", xlabel="recall", ylabel="precision")
axes[1].legend()
axes[2].hist([p_val[y_val == 0], p_val[y_val == 1]], bins=40, label=["on time", "late"], alpha=0.7)
axes[2].set(title="Predicted probability by outcome (validation)", xlabel="P(late)")
axes[2].legend()
save_fig("03_classifier_validation_curves")

# %% [markdown]
# ## 6. XGBoost quantile regressor — delay days (p50 / p90)
# Target: `delay_days = real − scheduled` (label only). One multi-quantile model with pinball loss
# (`reg:quantileerror`, α = 0.5 and 0.9). Baselines: global quantiles and per-shipping-mode quantiles.

# %%
QUANTILES = np.array([0.5, 0.9])
reg = xgb.XGBRegressor(
    objective="reg:quantileerror", quantile_alpha=QUANTILES, n_estimators=2000, early_stopping_rounds=100,
    learning_rate=0.05, max_depth=5, min_child_weight=10, subsample=0.8, colsample_bytree=0.8,
    tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1,
)
reg.fit(Xt_train, d_train, eval_set=[(Xt_val, d_val)], verbose=False)


def predict_delay(Xt: pd.DataFrame) -> np.ndarray:
    q = reg.predict(Xt).reshape(-1, 2)
    q[:, 1] = np.maximum(q[:, 1], q[:, 0])  # enforce p90 >= p50
    return q


def reg_metrics(y_true, q) -> dict:
    return {
        "mae_p50": mean_absolute_error(y_true, q[:, 0]),
        "pinball_p50": mean_pinball_loss(y_true, q[:, 0], alpha=0.5),
        "pinball_p90": mean_pinball_loss(y_true, q[:, 1], alpha=0.9),
        "p90_coverage": float(np.mean(y_true <= q[:, 1])),
    }


mode_q = train_df.groupby("shipping_mode").delay_days.quantile(QUANTILES.tolist()).unstack()
global_q = np.quantile(d_train, QUANTILES)
reg_baselines = {
    "global_quantiles": lambda X: np.tile(global_q, (len(X), 1)),
    "shipping_mode_quantiles": lambda X: mode_q.loc[X["shipping_mode"]].to_numpy(),
}
q_val = predict_delay(Xt_val)
reg_val = pd.DataFrame({**{n: reg_metrics(d_val, fn(X_val)) for n, fn in reg_baselines.items()},
                        "xgboost_quantile": reg_metrics(d_val, q_val)}).T
print("best iteration:", reg.best_iteration)
reg_val.round(4)

# %% [markdown]
# ## 7. SHAP explanations
# TreeSHAP on the classifier: global importance + per-row explanations. At serving time the API uses XGBoost's
# built-in `pred_contribs=True` (the same TreeSHAP algorithm), verified equal below, and sums one-hot columns
# back to their feature group.

# %%
# Early stopping keeps 100 extra trees in the booster; slice to the best iteration so the exported
# boosters reproduce sklearn's predict() exactly.
clf_booster = best_clf.get_booster()[: best_clf.best_iteration + 1]
reg_booster = reg.get_booster()[: reg.best_iteration + 1]
assert np.allclose(clf_booster.predict(xgb.DMatrix(Xt_val)), p_val, atol=1e-5)

shap_sample = Xt_val.sample(n=min(3000, len(Xt_val)), random_state=RANDOM_STATE)
contribs = clf_booster.predict(xgb.DMatrix(shap_sample), pred_contribs=True)  # last column = bias
shap_values = contribs[:, :-1]
try:
    import shap

    explainer = shap.TreeExplainer(clf_booster)
    shap_lib_values = explainer.shap_values(shap_sample)
    print("max |shap lib - pred_contribs|:", float(np.abs(shap_lib_values - shap_values).max()))
    shap.summary_plot(shap_lib_values, shap_sample, max_display=20, show=False)
    save_fig("04_shap_beeswarm")
except Exception as exc:  # SHAP version issues must not block the export
    print("shap library plot skipped:", exc)

grouped = (pd.DataFrame(np.abs(shap_values), columns=FEATURE_GROUPS).T.groupby(level=0).sum().T.mean()
           .sort_values(ascending=False))
GLOBAL_IMPORTANCE = grouped.round(5)
ax = grouped.rename(ldr_features.GROUP_LABELS).iloc[::-1].plot(kind="barh", figsize=(8, 6))
ax.set_title("Mean |SHAP| by feature group (log-odds, validation sample)")
save_fig("05_shap_grouped_importance")


def explain_row(i: int, top_k: int = 5) -> pd.DataFrame:
    row = pd.Series(shap_values[i], index=FEATURE_GROUPS).groupby(level=0).sum()
    return row.reindex(row.abs().sort_values(ascending=False).index).head(top_k).to_frame("shap (log-odds)")


explain_row(0)

# %% [markdown]
# ## 8. Threshold selection + business simulation (validation split)
# **Policy simulated:** when an order's P(late) ≥ *t*, upgrade it to a faster carrier at order time while keeping
# the original promise date.
#
# * **Upgrade paths & cost (assumptions, editable in the dashboard):** Standard → First Class ($10),
#   Second → First Class ($6), First Class → Same Day ($15); Same Day has no faster mode.
# * **Efficacy (data-driven):** probability that the faster mode's *real* shipping days fit inside the *original*
#   promise, estimated from the training split, × a realization factor (0.7) for capacity/handling risk.
# * **Cost of a late delivery:** $35 (refund, support contact, churn risk).
#
# net value(t) = Σ_modes [ TP_m · efficacy_m · late_cost − flagged_m · upgrade_cost_m ]
#
# The operating threshold is chosen on **validation** and only *reported* on test.

# %%
BUSINESS = {
    "late_cost_usd": 35.0,
    "realization_rate": 0.7,
    "upgrade_paths": {
        "Standard Class": {"to": "First Class", "cost_usd": 10.0},
        "Second Class": {"to": "First Class", "cost_usd": 6.0},
        "First Class": {"to": "Same Day", "cost_usd": 15.0},
        "Same Day": {"to": None, "cost_usd": 0.0},
    },
}
SCHED = ldr_features.SCHEDULED_DAYS_BY_MODE
for mode, path in BUSINESS["upgrade_paths"].items():
    if path["to"] is None:
        path["empirical_on_time_rate"] = 0.0
    else:
        faster_real = train_df.loc[train_df.shipping_mode == path["to"], "real_days"]
        path["empirical_on_time_rate"] = round(float((faster_real <= SCHED[mode]).mean()), 4)
MODES = list(BUSINESS["upgrade_paths"])
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
pd.DataFrame(BUSINESS["upgrade_paths"]).T

# %%
def threshold_sweep(y_true, proba, modes, thresholds=THRESHOLDS) -> list[dict]:
    """Per-threshold confusion counts, overall and per shipping mode (feeds the dashboard slider)."""
    y_true, proba, modes = np.asarray(y_true), np.asarray(proba), np.asarray(modes)
    rows = []
    for t in thresholds:
        flag = proba >= t
        tp = int((flag & (y_true == 1)).sum()); fp = int((flag & (y_true == 0)).sum())
        fn = int((~flag & (y_true == 1)).sum()); tn = int((~flag & (y_true == 0)).sum())
        per_mode = {m: {"flagged": int(flag[modes == m].sum()),
                        "flagged_late": int((flag & (y_true == 1))[modes == m].sum()),
                        "orders": int((modes == m).sum()),
                        "late": int((y_true == 1)[modes == m].sum())} for m in MODES}
        rows.append({"threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                     "precision": tp / (tp + fp) if tp + fp else 0.0,
                     "recall": tp / (tp + fn) if tp + fn else 0.0,
                     "f1": 2 * tp / (2 * tp + fp + fn) if tp else 0.0,
                     "per_mode": per_mode})
    return rows


def business_curve(sweep: list[dict], business: dict = BUSINESS) -> pd.DataFrame:
    out = []
    for row in sweep:
        spend = avoided = 0.0
        upgrades = 0
        for m, s in row["per_mode"].items():
            path = business["upgrade_paths"][m]
            if path["to"] is None:
                continue
            eff = path["empirical_on_time_rate"] * business["realization_rate"]
            upgrades += s["flagged"]
            spend += s["flagged"] * path["cost_usd"]
            avoided += s["flagged_late"] * eff
        saved = avoided * business["late_cost_usd"]
        out.append({"threshold": row["threshold"], "upgrades": upgrades, "late_avoided": avoided,
                    "upgrade_spend": spend, "value_saved": saved, "net_value": saved - spend,
                    "precision": row["precision"], "recall": row["recall"], "f1": row["f1"]})
    return pd.DataFrame(out)


val_sweep = threshold_sweep(y_val, p_val, val_df.shipping_mode)
val_curve = business_curve(val_sweep)
T_BUSINESS = float(val_curve.loc[val_curve.net_value.idxmax(), "threshold"])
T_F1 = float(val_curve.loc[val_curve.f1.idxmax(), "threshold"])
print(f"business-optimal threshold (val): {T_BUSINESS} | F1-optimal threshold (val): {T_F1}")

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
axes[0].plot(val_curve.threshold, val_curve.value_saved, label="value of late deliveries avoided")
axes[0].plot(val_curve.threshold, val_curve.upgrade_spend, label="upgrade spend")
axes[0].plot(val_curve.threshold, val_curve.net_value, label="net value", lw=2.5, color="black")
axes[0].axvline(T_BUSINESS, ls="--", color="red", label=f"t* = {T_BUSINESS}")
axes[0].set(title="Business simulation (validation)", xlabel="threshold", ylabel="USD")
axes[0].legend()
axes[1].plot(val_curve.threshold, val_curve.precision, label="precision")
axes[1].plot(val_curve.threshold, val_curve.recall, label="recall (late)")
axes[1].plot(val_curve.threshold, val_curve.f1, label="F1")
axes[1].axvline(T_BUSINESS, ls="--", color="red")
axes[1].axvline(T_F1, ls=":", color="grey", label=f"F1-opt = {T_F1}")
axes[1].set(title="Threshold sweep (validation)", xlabel="threshold")
axes[1].legend()
save_fig("06_validation_threshold_business")

# %% [markdown]
# ### Risk tiers (deterministic — used by the Risk Assessment agent)
# * **critical:** P(late) ≥ `critical` **or** (P(late) ≥ `high` and p90 delay ≥ `critical_p90_delay_days`)
# * **high:** P(late) ≥ `high` (= operating threshold t*, i.e. the order would be actioned)
# * **medium:** P(late) ≥ `medium`
# * **low:** otherwise
#
# Predicted probabilities cluster by shipping mode (Same Day before/after the 12:00 cut-off ≈ 0.05 / 0.95,
# Standard ≈ 0.40, Second ≈ 0.80, First ≈ 1.0), so tier bounds sit between those clusters.

# %%
RISK_TIERS = {
    "medium": 0.25,
    "high": T_BUSINESS,
    "critical": max(0.75, round(T_BUSINESS + 0.1, 2)),
    "critical_p90_delay_days": 3.0,
}


def risk_tier(p: float, p90: float, tiers: dict = RISK_TIERS) -> str:
    if p >= tiers["critical"] or (p >= tiers["high"] and p90 >= tiers["critical_p90_delay_days"]):
        return "critical"
    if p >= tiers["high"]:
        return "high"
    if p >= tiers["medium"]:
        return "medium"
    return "low"


val_tiers = pd.Series([risk_tier(p, q) for p, q in zip(p_val, q_val[:, 1])])
print(RISK_TIERS)
pd.DataFrame({"share": val_tiers.value_counts(normalize=True).round(3),
              "late_rate": pd.Series(y_val).groupby(val_tiers).mean().round(3)})

# %% [markdown]
# ## 9. Final evaluation on the held-out TEST split (run once)

# %%
p_test = best_clf.predict_proba(Xt_test)[:, 1]
q_test = predict_delay(Xt_test)

test_rows = {}
for name, fn in baselines.items():
    test_rows[name] = clf_metrics(y_test, fn(X_test))
test_rows["xgboost@0.5"] = clf_metrics(y_test, p_test, 0.5)
test_rows[f"xgboost@t*={T_BUSINESS}"] = clf_metrics(y_test, p_test, T_BUSINESS)
test_rows[f"xgboost@f1opt={T_F1}"] = clf_metrics(y_test, p_test, T_F1)
test_compare = pd.DataFrame(test_rows).T
reg_test = pd.DataFrame({**{n: reg_metrics(d_test, fn(X_test)) for n, fn in reg_baselines.items()},
                         "xgboost_quantile": reg_metrics(d_test, q_test)}).T
display(test_compare.round(4))
display(reg_test.round(4))

# %%
test_sweep = threshold_sweep(y_test, p_test, test_df.shipping_mode)
test_curve = business_curve(test_sweep)
at_t = test_curve.loc[np.isclose(test_curve.threshold, T_BUSINESS)].iloc[0]
upgrade_all = business_curve(threshold_sweep(y_test, np.ones(len(y_test)), test_df.shipping_mode, [0.5])).iloc[0]
oracle = business_curve(threshold_sweep(y_test, y_test.astype(float), test_df.shipping_mode, [0.5])).iloc[0]
business_summary = pd.DataFrame({
    f"model policy (t*={T_BUSINESS})": at_t, "upgrade every order": upgrade_all, "oracle (perfect foresight)": oracle,
}).T[["upgrades", "late_avoided", "upgrade_spend", "value_saved", "net_value"]]
display(business_summary.round(1))

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
axes[0].plot(test_curve.threshold, test_curve.value_saved, label="value of late deliveries avoided")
axes[0].plot(test_curve.threshold, test_curve.upgrade_spend, label="upgrade spend")
axes[0].plot(test_curve.threshold, test_curve.net_value, lw=2.5, color="black", label="net value")
axes[0].axvline(T_BUSINESS, ls="--", color="red", label=f"t* = {T_BUSINESS} (chosen on val)")
axes[0].set(title="Business simulation (TEST)", xlabel="threshold", ylabel="USD")
axes[0].legend()
ConfusionMatrixDisplay(confusion_matrix(y_test, (p_test >= T_BUSINESS).astype(int)),
                       display_labels=["on time", "late"]).plot(ax=axes[1], colorbar=False)
axes[1].set_title(f"Confusion matrix (TEST, t* = {T_BUSINESS})")
save_fig("07_test_business_and_confusion")

# %% [markdown]
# ## 10. Export the versioned model bundle
# ```
# model-bundle/
# ├── ldr_features.py        feature engineering (imported by the API)
# ├── preprocessor.joblib    fitted sklearn Pipeline (features + one-hot)
# ├── classifier.json        XGBoost booster (native format, version-robust)
# ├── regressor.json         XGBoost multi-quantile booster (p50, p90)
# ├── metadata.json          schema, feature names/groups, thresholds, tiers, metrics, versions
# ├── overview.json          aggregates + test threshold sweep for the dashboard
# └── sample_orders.json     200 held-out test orders for demos
# ```

# %%
def r4(x):
    return None if x is None else round(float(x), 4)


def df_records(frame: pd.DataFrame) -> dict:
    return {idx: {k: r4(v) for k, v in row.items()} for idx, row in frame.iterrows()}


# Vocabulary of valid business values (all splits): the API must accept e.g. product categories introduced
# after the training window; the encoder maps values unseen in training to the "infrequent" bucket.
ref = model_df
hierarchy = {}
for (mkt, reg_name, country), _ in ref.groupby(["market", "order_region", "order_country"]):
    hierarchy.setdefault(mkt, {}).setdefault(reg_name, []).append(country)
country_states = {c: sorted(s.unique().tolist()) for c, s in ref.groupby("order_country").order_state}
dept_categories = {d: sorted(s.unique().tolist()) for d, s in ref.groupby("department_name").category_name}

input_schema = {}
for col in ldr_features.CATEGORICAL_INPUTS:
    input_schema[col] = {"type": "categorical", "values": sorted(ref[col].unique().tolist()),
                         "default": ref[col].mode().iloc[0]}
for col in ldr_features.NUMERIC_INPUTS:
    input_schema[col] = {"type": "number", "min": float(ref[col].min()), "max": float(ref[col].max()),
                         "default": float(ref[col].median())}
input_schema["order_date"] = {"type": "datetime", "min": str(model_df.order_date.min()),
                              "max": str(model_df.order_date.max())}

metadata = {
    "bundle_version": BUNDLE_VERSION,
    "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    "model_name": "late-delivery-risk-xgb",
    "library_versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                         "xgboost": xgb.__version__, "pandas": pd.__version__, "numpy": np.__version__},
    "files": {"preprocessor": "preprocessor.joblib", "classifier": "classifier.json",
              "regressor": "regressor.json", "features_module": "ldr_features.py"},
    "input_columns": ldr_features.INPUT_COLUMNS,
    "input_schema": input_schema,
    "hierarchy": {"market_region_country": hierarchy, "country_states": country_states,
                  "department_categories": dept_categories},
    "scheduled_days_by_mode": SCHED,
    "model_feature_names": MODEL_FEATURE_NAMES,
    "feature_groups": FEATURE_GROUPS,
    "group_labels": ldr_features.GROUP_LABELS,
    "global_importance": GLOBAL_IMPORTANCE.to_dict(),
    "thresholds": {"operating": T_BUSINESS, "f1_optimal": T_F1, "selected_on": "validation",
                   "selection_rule": "max net business value"},
    "risk_tiers": RISK_TIERS,
    "quantiles": QUANTILES.tolist(),
    "classifier_params": {**{k: r4(v) for k, v in CLF_PARAMS.items()}, "best_iteration": int(best_clf.best_iteration)},
    "regressor_best_iteration": int(reg.best_iteration),
    "split": {k: {kk: str(vv) for kk, vv in v.items()} for k, v in split_summary.T.to_dict().items()},
    "metrics": {
        "classifier_validation": df_records(val_compare),
        "classifier_test": df_records(test_compare),
        "regressor_validation": df_records(reg_val),
        "regressor_test": df_records(reg_test),
        "business_test": df_records(business_summary),
    },
    "business_assumptions": BUSINESS,
    "leakage_policy": {"dropped_leakage": LEAKAGE_COLUMNS, "dropped_pii": PII_COLUMNS,
                       "excluded_order_statuses": EXCLUDED_STATUSES},
}


def rate_table(frame: pd.DataFrame, col: str) -> list[dict]:
    g = frame.groupby(col).agg(orders=("is_late", "size"), late_rate=("is_late", "mean"),
                               avg_delay=("delay_days", "mean")).reset_index()
    return [{"key": str(r[col]), "orders": int(r.orders), "late_rate": r4(r.late_rate), "avg_delay": r4(r.avg_delay)}
            for _, r in g.sort_values("orders", ascending=False).iterrows()]


test_scored = test_df.assign(p_late=p_test)
monthly = model_df.groupby(model_df.order_date.dt.to_period("M")).agg(
    orders=("is_late", "size"), late_rate=("is_late", "mean"))
monthly_pred = test_scored.groupby(test_scored.order_date.dt.to_period("M")).p_late.mean()
overview = {
    "generated_at": metadata["created_at"],
    "data_summary": {"rows_raw": rows_raw, "rows_excluded": int(excluded_mask.sum()), "rows_model": len(model_df),
                     "late_rate": r4(model_df.is_late.mean()), "date_min": str(model_df.order_date.min()),
                     "date_max": str(model_df.order_date.max())},
    "split": metadata["split"],
    "late_rate_by": {"shipping_mode": rate_table(model_df, "shipping_mode"),
                     "market": rate_table(model_df, "market"),
                     "order_region": rate_table(model_df, "order_region"),
                     "customer_segment": rate_table(model_df, "customer_segment"),
                     "order_hour": rate_table(model_df.assign(order_hour=model_df.order_date.dt.hour), "order_hour")},
    "lanes": [{"shipping_mode": r.shipping_mode, "market": r.market, "orders": int(r.orders),
               "late_rate": r4(r.late_rate), "predicted_risk_test": r4(r.p_late) if pd.notna(r.p_late) else None}
              for _, r in model_df.groupby(["shipping_mode", "market"]).agg(orders=("is_late", "size"),
                                                                           late_rate=("is_late", "mean"))
              .join(test_scored.groupby(["shipping_mode", "market"]).p_late.mean()).reset_index().iterrows()],
    "monthly": [{"month": str(m), "orders": int(r.orders), "late_rate": r4(r.late_rate),
                 "predicted_late_rate": r4(monthly_pred.get(m)) if m in monthly_pred.index else None}
                for m, r in monthly.iterrows()],
    "test_threshold_sweep": [{k: (r4(v) if isinstance(v, float) else v) for k, v in row.items()} for row in test_sweep],
    "business_defaults": BUSINESS,
    "recommended_threshold": T_BUSINESS,
    "risk_tiers": RISK_TIERS,
    "global_importance": [{"group": g, "label": ldr_features.GROUP_LABELS[g], "mean_abs_shap": r4(v)}
                          for g, v in GLOBAL_IMPORTANCE.items()],
    "test_metrics": {"classifier": metadata["metrics"]["classifier_test"],
                     "regressor": metadata["metrics"]["regressor_test"]},
}

sample_idx = (test_df.groupby("is_late", group_keys=False)
              .apply(lambda g: g.sample(n=min(100, len(g)), random_state=RANDOM_STATE)).index)
samples = []
for i in sample_idx:
    row = test_df.loc[i]
    order = {c: (row[c].isoformat() if c == "order_date" else
                 (float(row[c]) if c in ldr_features.NUMERIC_INPUTS else str(row[c]))) for c in INPUT_COLUMNS}
    samples.append({"sample_id": f"T{int(row.order_id)}-{i}", "order": order,
                    "actual": {"is_late": int(row.is_late), "delay_days": float(row.delay_days)},
                    "model": {"p_late": r4(p_test[i]), "delay_p50": r4(q_test[i, 0]), "delay_p90": r4(q_test[i, 1])}})

joblib.dump(preprocessor, BUNDLE_DIR / "preprocessor.joblib")
clf_booster.save_model(BUNDLE_DIR / "classifier.json")
reg_booster.save_model(BUNDLE_DIR / "regressor.json")
(BUNDLE_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")
(BUNDLE_DIR / "overview.json").write_text(json.dumps(overview, indent=2, default=str), encoding="utf-8")
(BUNDLE_DIR / "sample_orders.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
(REPORTS_DIR / "metrics.json").write_text(json.dumps(metadata["metrics"], indent=2, default=str), encoding="utf-8")
for f in sorted(BUNDLE_DIR.iterdir()):
    print(f"{f.name:<24} {f.stat().st_size / 1024:8.1f} KB")

# %% [markdown]
# ### Reload smoke test
# Loads the bundle exactly the way the API does (fresh objects from disk) and checks predictions match.

# %%
meta = json.loads((BUNDLE_DIR / "metadata.json").read_text(encoding="utf-8"))
pre2 = joblib.load(BUNDLE_DIR / "preprocessor.joblib")
clf2 = xgb.Booster(); clf2.load_model(BUNDLE_DIR / "classifier.json")
reg2 = xgb.Booster(); reg2.load_model(BUNDLE_DIR / "regressor.json")

demo = pd.DataFrame([s["order"] for s in samples[:50]])
dm = xgb.DMatrix(pd.DataFrame(pre2.transform(demo), columns=meta["model_feature_names"]).astype(np.float32))
p2 = clf2.predict(dm)
q2 = reg2.predict(dm).reshape(-1, 2)
assert np.allclose(p2, [s["model"]["p_late"] for s in samples[:50]], atol=1e-4)
assert np.allclose(q2[:, 0], [s["model"]["delay_p50"] for s in samples[:50]], atol=1e-3)
c2 = clf2.predict(dm, pred_contribs=True)
assert np.allclose(1 / (1 + np.exp(-c2.sum(axis=1))), p2, atol=1e-4), "SHAP contributions must sum to the logit"
print("bundle reload OK — predictions and SHAP additivity verified")

# %% [markdown]
# ### Download (Colab only)
# Downloads `model-bundle.zip` (+ figures/metrics). Unzip it into the project root so you get `model-bundle/`
# and `reports/` next to `api/`.

# %%
if IN_COLAB:
    from google.colab import files

    import zipfile

    archive = Path("/content/model-bundle.zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in (BUNDLE_DIR, REPORTS_DIR):
            for f in folder.rglob("*"):
                if f.is_file() and "__pycache__" not in f.parts:
                    zf.write(f, f.relative_to(ROOT))  # -> model-bundle/... and reports/...
    print("archive:", archive, f"{archive.stat().st_size / 1e6:.1f} MB")
    files.download(str(archive))
else:
    print("Local run: bundle written to", BUNDLE_DIR)
