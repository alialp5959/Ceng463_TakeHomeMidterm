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


# ---------------------------------------------------------------------------
# Tree-based models (Q4). Trees are invariant to monotone feature transforms,
# so they use the "tree" preprocessor: median imputation (+ indicator), no
# scaling, ordinal-coded categoricals.
# ---------------------------------------------------------------------------
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils._param_validation import StrOptions
from sklearn.utils.class_weight import compute_sample_weight


class BalancedGradientBoostingClassifier(GradientBoostingClassifier):
    """GradientBoostingClassifier with a ``class_weight`` option.

    sklearn's GradientBoostingClassifier has no ``class_weight`` parameter, only
    ``sample_weight`` in ``fit``. This subclass turns ``class_weight="balanced"``
    into per-row weights computed from the labels of the data passed to ``fit``
    (i.e. the training fold), so it can be tuned like the other models.
    """

    _parameter_constraints = {**GradientBoostingClassifier._parameter_constraints,
                              "class_weight": [None, StrOptions({"balanced"})]}

    def __init__(self, *, n_estimators=100, learning_rate=0.1, max_depth=3, subsample=1.0,
                 min_samples_leaf=1, class_weight=None, random_state=None):
        super().__init__(n_estimators=n_estimators, learning_rate=learning_rate, max_depth=max_depth,
                         subsample=subsample, min_samples_leaf=min_samples_leaf, random_state=random_state)
        self.class_weight = class_weight

    def fit(self, X, y, sample_weight=None):
        if self.class_weight is not None:
            w = compute_sample_weight(self.class_weight, y)
            sample_weight = w if sample_weight is None else sample_weight * w
        return super().fit(X, y, sample_weight=sample_weight)


def make_tree(**params):
    return Pipeline([("pre", make_bank_preprocessor("tree")),
                     ("clf", DecisionTreeClassifier(random_state=SEED).set_params(**params))])


def make_rf(**params):
    clf = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=SEED)
    return Pipeline([("pre", make_bank_preprocessor("tree")), ("clf", clf.set_params(**params))])


def make_adaboost(**params):
    """AdaBoost (SAMME) with a decision-tree base learner (stump by default).

    Base-learner settings are reached as ``clf__estimator__max_depth`` and
    ``clf__estimator__class_weight``.
    """
    clf = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=SEED),
                             random_state=SEED)
    return Pipeline([("pre", make_bank_preprocessor("tree")), ("clf", clf.set_params(**params))])


def make_gb(**params):
    clf = BalancedGradientBoostingClassifier(random_state=SEED)
    return Pipeline([("pre", make_bank_preprocessor("tree")), ("clf", clf.set_params(**params))])
