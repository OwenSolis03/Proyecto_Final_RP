"""Modelos base y utilidades de entrenamiento reproducibles."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SEED, SIEVE_DIAMETERS_MM
from src.metrica import asegurar_curva_valida


class ModeloCurvaPromedio:
    """Línea base trivial: predice la curva granulométrica promedio de entrenamiento."""

    def __init__(self) -> None:
        self.curva_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ModeloCurvaPromedio":
        self.curva_ = np.mean(y, axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.curva_ is not None, "El modelo debe entrenarse antes de predecir."
        return np.tile(self.curva_, (len(X), 1))


class ModeloCurvaMediana:
    """Línea base trivial: predice la curva granulométrica mediana de entrenamiento."""

    def __init__(self) -> None:
        self.curva_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ModeloCurvaMediana":
        self.curva_ = np.median(y, axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.curva_ is not None, "El modelo debe entrenarse antes de predecir."
        return np.tile(self.curva_, (len(X), 1))


def crear_ridge(alpha: float = 10.0) -> Pipeline:
    """Regresión Ridge multi-salida con estandarización de atributos."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )


class EnsambleOpcionB:
    """Ensamble 50% ExtraTrees(L1, d=3) + 30% KNN(k=7, L1) + 20% Ridge(Semivariograma)."""

    def __init__(self, n_set_b: int = 18, n_cd_vario: int = 40) -> None:
        self.n_set_b = n_set_b
        self.n_cd_vario = n_cd_vario

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EnsambleOpcionB":
        idx_cd_fin = self.n_set_b + self.n_cd_vario
        self.et_ = ExtraTreesRegressor(
            n_estimators=300,
            max_depth=3,
            criterion="absolute_error",
            random_state=SEED,
            n_jobs=-1,
        ).fit(X[:, : self.n_set_b], y)
        self.knn_ = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "knn",
                    KNeighborsRegressor(
                        n_neighbors=7,
                        metric="manhattan",
                        weights="distance",
                    ),
                ),
            ]
        ).fit(X[:, self.n_set_b : idx_cd_fin], y)
        self.ridge_ = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=10.0)),
            ]
        ).fit(X[:, idx_cd_fin:], y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx_cd_fin = self.n_set_b + self.n_cd_vario
        p_et = self.et_.predict(X[:, : self.n_set_b])
        p_knn = self.knn_.predict(X[:, self.n_set_b : idx_cd_fin])
        p_ridge = self.ridge_.predict(X[:, idx_cd_fin:])
        return 0.50 * p_et + 0.30 * p_knn + 0.20 * p_ridge


class ExtraTreesMedianaL1:
    """ExtraTrees entrenado con criterio L1 que agrega la mediana entre árboles."""

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: int = 3,
        max_features: float | str = 0.6,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ExtraTreesMedianaL1":
        self.modelo_ = ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            max_features=self.max_features,
            criterion="absolute_error",
            random_state=SEED,
            n_jobs=-1,
        ).fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.stack([e.predict(X) for e in self.modelo_.estimators_], axis=0)
        return np.median(preds, axis=0)


class YScaledRidge:
    """Regresión Ridge con estandarización tanto de entradas X como de salidas Y."""

    def __init__(self, alpha: float = 100.0) -> None:
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> "YScaledRidge":
        self.x_scaler_ = StandardScaler()
        self.y_scaler_ = StandardScaler()
        Xs = self.x_scaler_.fit_transform(X)
        ys = self.y_scaler_.fit_transform(y)
        self.ridge_ = Ridge(alpha=self.alpha).fit(Xs, ys)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = self.x_scaler_.transform(X)
        pred = np.asarray(self.ridge_.predict(Xs))
        if pred.ndim == 1:
            pred = pred.reshape(1, -1)
        return self.y_scaler_.inverse_transform(pred)


class RegresionLogisticaEMD:
    """Regresión logística multinomial (softmax -> cumsum * 100) optimizada con EMD."""

    def __init__(
        self,
        l2: float = 2.5,
        lr: float = 0.05,
        steps: int = 400,
    ) -> None:
        self.l2 = l2
        self.lr = lr
        self.steps = steps

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RegresionLogisticaEMD":
        torch.manual_seed(SEED)
        self.scaler_ = StandardScaler()
        Xs = torch.tensor(self.scaler_.fit_transform(X), dtype=torch.float32)
        yt = torch.tensor(y[:, :-1], dtype=torch.float32)
        pesos_log = torch.tensor(np.diff(np.log10(SIEVE_DIAMETERS_MM)), dtype=torch.float32)

        inc = np.clip(np.diff(np.hstack([[0.0], y.mean(axis=0)])) / 100.0, 1e-4, 1.0)
        inc /= inc.sum()

        self.lin_ = nn.Linear(Xs.shape[1], len(SIEVE_DIAMETERS_MM))
        nn.init.zeros_(self.lin_.weight)
        with torch.no_grad():
            self.lin_.bias.copy_(torch.tensor(np.log(inc), dtype=torch.float32))

        opt = torch.optim.Adam(self.lin_.parameters(), lr=self.lr)
        for _ in range(self.steps):
            opt.zero_grad()
            probs = torch.softmax(self.lin_(Xs), dim=1)
            cdf = torch.cumsum(probs, dim=1) * 100.0
            emd = torch.mean(torch.sum(torch.abs(yt - cdf[:, :-1]) * pesos_log[None, :], dim=1))
            loss = emd + self.l2 * torch.sum(self.lin_.weight**2)
            loss.backward()
            opt.step()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xs = torch.tensor(self.scaler_.transform(X), dtype=torch.float32)
        with torch.no_grad():
            probs = torch.softmax(self.lin_(Xs), dim=1)
            cdf = (torch.cumsum(probs, dim=1) * 100.0).numpy()
        cdf[:, -1] = 100.0
        return cdf


class EspecialistasPorTamiz:
    """Combina un modelo especialista para tamices finos (<corte) y otro para gruesos (>=corte)."""

    def __init__(
        self,
        modelo_fino: object,
        modelo_grueso: object,
        corte: int = 6,
        usar_h_grueso: bool = False,
        n_set_b: int = 18,
    ) -> None:
        self.modelo_fino = modelo_fino
        self.modelo_grueso = modelo_grueso
        self.corte = corte
        self.usar_h_grueso = usar_h_grueso
        self.n_set_b = n_set_b

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EspecialistasPorTamiz":
        Xf = X[:, : self.n_set_b]
        Xg = X[:, self.n_set_b :] if self.usar_h_grueso else X[:, : self.n_set_b]
        self.modelo_fino.fit(Xf, y)
        self.modelo_grueso.fit(Xg, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xf = X[:, : self.n_set_b]
        Xg = X[:, self.n_set_b :] if self.usar_h_grueso else X[:, : self.n_set_b]
        pf = self.modelo_fino.predict(Xf)
        pg = self.modelo_grueso.predict(Xg)
        combinado = np.hstack([pf[:, : self.corte], pg[:, self.corte :]])
        return asegurar_curva_valida(combinado)
