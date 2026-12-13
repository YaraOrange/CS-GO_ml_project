"""Преобразования и обученные модели, общие для этапов 3 и 4."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def ratio_or_zero(numerator, denominator):
    num = numerator.to_numpy(dtype=float)
    den = denominator.to_numpy(dtype=float)
    out = np.zeros(len(num))
    np.divide(num, den, out=out, where=den > 0)
    return pd.Series(out, index=numerator.index)


class TeamAdvantage(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        bomb = X["bomb_planted"].astype(int)

        alive_diff = X["ct_players_alive"] - X["t_players_alive"]
        ct_hp = ratio_or_zero(X["ct_health"], X["ct_players_alive"])
        t_hp = ratio_or_zero(X["t_health"], X["t_players_alive"])

        X["alive_diff"] = alive_diff
        X["health_diff"] = X["ct_health"] - X["t_health"]
        X["armor_diff"] = X["ct_armor"] - X["t_armor"]
        X["money_diff"] = X["ct_money"] - X["t_money"]

        X["ct_health_per_alive"] = ct_hp
        X["t_health_per_alive"] = t_hp
        X["health_per_alive_diff"] = ct_hp - t_hp

        X["bomb_x_time"] = bomb * X["time_left"]
        X["bomb_x_alive_diff"] = bomb * alive_diff
        return X


@dataclass
class FittedStack:
    """Объединяет обученные базовые модели и метамодель, обученную на OOF-прогнозах."""

    base_models: dict[str, Pipeline]
    meta_model: LogisticRegression

    @property
    def classes_(self):
        return self.meta_model.classes_

    def predict_proba(self, X):
        probabilities = {}
        for name in self.meta_model.feature_names_in_:
            model = self.base_models[name]
            ct = np.flatnonzero(model.classes_ == 1).item()
            probabilities[name] = model.predict_proba(X)[:, ct]
        return self.meta_model.predict_proba(pd.DataFrame(probabilities, index=X.index))
