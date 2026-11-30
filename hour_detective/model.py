"""Ensemble used for the Hour Detective challenge.

Target is log1p(hours_spent), so plain squared error on that target is exactly
the competition metric (RMSLE). Predictions are mapped back with expm1.
"""
import numpy as np
from sklearn.compose import ColumnTransformer, make_column_transformer
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

from .features import CATEGORICAL, build_features

HOURS_MIN, HOURS_MAX = 0.1, 140.7       # observed floor and the cap in the data
W_HGB = 0.6                             # blend weight; ExtraTrees gets 1 - W_HGB
N_BAG = 5


def _hgb(cols, seed):
    cats = [c for c in cols if c in CATEGORICAL]
    nums = [c for c in cols if c not in CATEGORICAL]
    ct = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan), cats)],
        remainder="passthrough", verbose_feature_names_out=False)
    model = HistGradientBoostingRegressor(
        loss="squared_error", learning_rate=0.02, max_iter=500, max_leaf_nodes=16,
        min_samples_leaf=25, l2_regularization=3.0, max_features=0.4,
        categorical_features=[True] * len(cats) + [False] * len(nums), random_state=seed)
    return Pipeline([("ct", ct), ("m", model)])


def _et(cols, seed):
    cats = [c for c in cols if c in CATEGORICAL]
    nums = [c for c in cols if c not in CATEGORICAL]
    prep = make_column_transformer(
        (SimpleImputer(strategy="median", add_indicator=True), nums),
        (OneHotEncoder(handle_unknown="ignore", min_frequency=10, sparse_output=False), cats))
    return make_pipeline(prep, ExtraTreesRegressor(
        n_estimators=300, min_samples_leaf=3, max_features=0.8, n_jobs=-1, random_state=seed))


class HourDetective:
    def fit(self, df, hours):
        X = build_features(df)
        self.cols_ = list(X.columns)
        y = np.log1p(np.asarray(hours, dtype=float))
        self.hgbs_ = [_hgb(self.cols_, s).fit(X, y) for s in range(N_BAG)]
        self.et_ = _et(self.cols_, 0).fit(X, y)
        return self

    def predict_log1p(self, df):
        X = build_features(df).reindex(columns=self.cols_)   # tolerate missing/extra columns
        p_hgb = np.mean([m.predict(X) for m in self.hgbs_], axis=0)
        return W_HGB * p_hgb + (1 - W_HGB) * self.et_.predict(X)

    def predict(self, df):
        hours = np.expm1(self.predict_log1p(df))
        return np.clip(hours, HOURS_MIN, HOURS_MAX)
