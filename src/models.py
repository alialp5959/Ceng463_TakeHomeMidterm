"""Unfitted model pipelines for the Bank Marketing classifiers (Q2, Q4, Q5).

Each factory returns a fresh ``Pipeline(preprocessing -> model)`` so that every
fitted statistic is learned inside the training fold only. Hyperparameters are
set with ``pipe.set_params(clf__C=...)`` or via GridSearchCV.
"""
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OrdinalEncoder

from src.config import SEED
from src.data import BANK_BINARY_DERIVED, BANK_CATEGORICAL, BANK_CATEGORY_SCHEMA, BANK_NUMERIC
from src.preprocessing import make_bank_preprocessor


def make_dummy():
    return Pipeline([("pre", make_bank_preprocessor("linear")),
                     ("clf", DummyClassifier(strategy="most_frequent"))])


def make_logreg(**params):
    clf = LogisticRegression(solver="liblinear", max_iter=5000, random_state=SEED)
    return Pipeline([("pre", make_bank_preprocessor("linear")), ("clf", clf.set_params(**params))])


def make_knn(**params):
    return Pipeline([("pre", make_bank_preprocessor("linear")),
                     ("clf", KNeighborsClassifier(**params))])


def make_gaussian_nb(**params):
    """GaussianNB on imputed + scaled numerics and one-hot categoricals."""
    return Pipeline([("pre", make_bank_preprocessor("linear")), ("clf", GaussianNB(**params))])


def make_categorical_preprocessor(n_bins: int = 10):
    """All-discrete representation for CategoricalNB.

    Numerics: median imputation -> quantile binning into at most ``n_bins`` bins
    (bin edges learned on the training fold). Categoricals: constant "missing"
    imputation -> ordinal codes over the fixed documented vocabulary, so a level
    that never occurs in a training fold (e.g. month = jan) still has a slot.
    """
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("bin", KBinsDiscretizer(n_bins=n_bins, encode="ordinal", strategy="quantile",
                                 quantile_method="averaged_inverted_cdf", subsample=None)),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OrdinalEncoder(categories=[BANK_CATEGORY_SCHEMA[c] for c in BANK_CATEGORICAL])),
    ])
    return ColumnTransformer([("num", num, BANK_NUMERIC), ("bin", "passthrough", BANK_BINARY_DERIVED),
                              ("cat", cat, BANK_CATEGORICAL)], verbose_feature_names_out=False)


def categorical_nb_min_categories(n_bins: int):
    return ([n_bins] * len(BANK_NUMERIC) + [2] * len(BANK_BINARY_DERIVED)
            + [len(BANK_CATEGORY_SCHEMA[c]) for c in BANK_CATEGORICAL])


def make_categorical_nb(n_bins: int = 10, **params):
    clf = CategoricalNB(min_categories=categorical_nb_min_categories(n_bins), **params)
    return Pipeline([("pre", make_categorical_preprocessor(n_bins)), ("clf", clf)])
