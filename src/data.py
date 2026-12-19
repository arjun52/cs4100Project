"""Loading, cleaning, and splitting the Elliptic Bitcoin dataset."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "elliptic_bitcoin_dataset"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
CACHE_PATH = RESULTS_DIR / "labeled.pkl"

# Feature file layout: txId, time step, 93 local features, 72 aggregated
# (neighborhood) features. The time step is used for splitting only, never as
# a model input, since test steps never appear in training.
LOCAL_FEATURES = [f"local_{i}" for i in range(1, 94)]
AGG_FEATURES = [f"agg_{i}" for i in range(1, 73)]
ALL_FEATURES = LOCAL_FEATURES + AGG_FEATURES

TRAIN_STEPS = list(range(1, 35))
TEST_STEPS = list(range(35, 50))
SUBTRAIN_STEPS = list(range(1, 30))   # used to fit models whose threshold is tuned
VAL_STEPS = list(range(30, 35))       # held-out tail of the training period
SHIFT_STEP = 43                       # dark-market shutdown (Weber et al., 2019)
PRE_STEPS = list(range(35, SHIFT_STEP))
POST_STEPS = list(range(SHIFT_STEP, 50))


def load_labeled(use_cache=True):
    """Return labeled transactions with columns txId, time_step, features, y.

    y = 1 for illicit (class "1"), 0 for licit (class "2"). Unknown-class
    transactions are dropped.
    """
    if use_cache and CACHE_PATH.exists():
        return pd.read_pickle(CACHE_PATH)

    feats = pd.read_csv(DATA_DIR / "elliptic_txs_features.csv", header=None,
                        names=["txId", "time_step"] + ALL_FEATURES)
    classes = pd.read_csv(DATA_DIR / "elliptic_txs_classes.csv")
    classes["class"] = classes["class"].astype(str)

    assert feats["txId"].is_unique, "duplicate transaction ids in features"
    assert feats.isna().sum().sum() == 0, "missing feature values"

    df = feats.merge(classes, on="txId", how="inner", validate="one_to_one")
    df = df[df["class"] != "unknown"].copy()
    df["y"] = (df["class"] == "1").astype(int)
    df = df.drop(columns="class").reset_index(drop=True)

    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_pickle(CACHE_PATH)
    return df


def by_steps(df, steps):
    return df[df["time_step"].isin(steps)]


def xy(df, features=ALL_FEATURES):
    return df[features], df["y"].to_numpy()


def data_summary(df):
    """Per-step class counts, used for the class-balance figure."""
    g = df.groupby("time_step")["y"]
    return pd.DataFrame({"n": g.size(), "illicit": g.sum(),
                         "licit": g.size() - g.sum()})
