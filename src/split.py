"""Fixed train/validation/test partitions: Bank Marketing (Q1, Q2, Q4, Q5) and California Housing (Q3)."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import SEED

TEST_SIZE = 0.20
VAL_SIZE = 0.20  # fraction of the *whole* dataset


def train_val_test_split(X, y, stratify: bool = True, seed: int = SEED, strata=None):
    """60 / 20 / 20 split. Returns X_train, X_val, X_test, y_train, y_val, y_test.

    The test part is split off first and must not be touched until the final
    evaluation. With ``stratify=True`` the split preserves the distribution of
    ``strata`` (default: the class label ``y``).
    """
    strata = (y if strata is None else pd.Series(np.asarray(strata), index=X.index)) if stratify else None
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=seed, stratify=strata,
    )
    val_rel = VAL_SIZE / (1.0 - TEST_SIZE)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=val_rel, random_state=seed,
        stratify=strata.loc[X_tmp.index] if stratify else None,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def bank_split(include_duration: bool = False, stratify: bool = True, seed: int = SEED):
    """Convenience wrapper: load, clean and split the Bank Marketing data."""
    from src.data import bank_xy, clean_bank, load_bank_raw

    X, y = bank_xy(clean_bank(load_bank_raw()), include_duration=include_duration)
    return train_val_test_split(X, y, stratify=stratify, seed=seed)


def housing_strata(X):
    """Income strata for the regression split (feature-based; the target is not used).

    ``median_income`` is the strongest predictor of house value, so keeping its
    distribution equal across partitions makes them comparable. Fixed,
    data-independent cut points (in units of 10,000 USD).
    """
    return pd.cut(X["median_income"], bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf], labels=False)


def housing_split(stratify: bool = True, seed: int = SEED):
    """Convenience wrapper: load, clean and split the California Housing data."""
    from src.data import clean_housing, housing_xy, load_housing_raw

    X, y = housing_xy(clean_housing(load_housing_raw()))
    return train_val_test_split(X, y, stratify=stratify, seed=seed, strata=housing_strata(X))
