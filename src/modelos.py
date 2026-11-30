"""Modelos base y utilidades de entrenamiento reproducibles.

Todos los modelos siguen la interfaz mínima de scikit-learn (``fit(X, y)`` que
devuelve ``self`` y ``predict(X)``), con ``y`` de forma ``(n, 11)``: el porcentaje
acumulado que pasa por cada tamiz de :data:`src.config.TARGET_COLS`. Así se pueden
pasar a :func:`src.validacion.evaluar_loocv_por_muestra` mediante una fábrica
``crear_modelo``.

Excepción: los modelos por muestra (:class:`SampleYScaledRidge`,
:class:`LogitYScaledRidge`, :class:`ProbitYScaledRidge`, :class:`EnsambleCleanHC3`
y :class:`EspecialistaGradualProbitYR`) necesitan saber a qué ``sample_id``
pertenece cada foto, porque entrenan y predicen sobre el promedio de las fotos
de cada muestra. Su interfaz es:

- Ridge por muestra: ``fit(X_photo, y_photo, sample_ids)``, ``predict_group(X_group)``
  y ``predict_groups(X_photo, sample_ids, orden_ids)``.
- Ensambles: ``fit_con_grupos(X_photo, y_photo, sample_ids)`` y
  ``predecir_muestras(X_photo, sample_ids, orden_ids)``.

Estos no son compatibles con :mod:`src.validacion`; la libreta 04 los evalúa con su
propia función ``evaluar_candidato``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
import torch
import torch.nn as nn
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import SEED, SIEVE_DIAMETERS_MM
from src.metrica import asegurar_curva_valida, asegurar_curva_valida_rtl


class ModeloCurvaPromedio:
    """Línea base trivial: predice la curva granulométrica promedio de entrenamiento.

    Ignora los atributos ``X``; sirve como referencia mínima que cualquier modelo
    real debe superar.

    Atributos
    ---------
    curva_ : np.ndarray | None
        Curva promedio ``(11,)`` aprendida en :meth:`fit`.
    """

    def __init__(self) -> None:
        self.curva_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ModeloCurvaPromedio":
        """Guarda la media por tamiz de ``y`` (``X`` no se usa)."""
        self.curva_ = np.mean(y, axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Repite la curva promedio para cada una de las ``len(X)`` filas."""
        assert self.curva_ is not None, "El modelo debe entrenarse antes de predecir."
        return np.tile(self.curva_, (len(X), 1))


class ModeloCurvaMediana:
    """Línea base trivial: predice la curva granulométrica mediana de entrenamiento.

    Igual que :class:`ModeloCurvaPromedio` pero con la mediana por tamiz, que es
    más robusta a muestras atípicas y suele ir mejor con una métrica L1 como la EMD.

    Atributos
    ---------
    curva_ : np.ndarray | None
        Curva mediana ``(11,)`` aprendida en :meth:`fit`.
    """

    def __init__(self) -> None:
        self.curva_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ModeloCurvaMediana":
        """Guarda la mediana por tamiz de ``y`` (``X`` no se usa)."""
        self.curva_ = np.median(y, axis=0)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Repite la curva mediana para cada una de las ``len(X)`` filas."""
        assert self.curva_ is not None, "El modelo debe entrenarse antes de predecir."
        return np.tile(self.curva_, (len(X), 1))


def crear_ridge(alpha: float = 10.0) -> Pipeline:
    """Regresión Ridge multi-salida con estandarización de atributos.

    Parámetros
    ----------
    alpha : float, opcional
        Fuerza de la regularización L2.

    Devuelve
    --------
    Pipeline
        ``StandardScaler`` seguido de ``Ridge``, sin entrenar.
    """
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=alpha)),
        ]
    )


class EnsambleOpcionB:
    """Ensamble 50% ExtraTrees(L1, d=3) + 30% KNN(k=7, L1) + 20% Ridge(Semivariograma).

    Espera una matriz ``X`` con tres bloques de columnas concatenados, en este orden:

    1. ``[0, n_set_b)``: atributos Set B -> ExtraTrees con criterio de error absoluto.
    2. ``[n_set_b, n_set_b + n_cd_vario)``: atributos Clean DoG + semivariograma ->
       KNN con distancia Manhattan, ponderado por distancia.
    3. ``[n_set_b + n_cd_vario, fin)``: bloque restante -> Ridge.

    La predicción final es el promedio ponderado 0.5 / 0.3 / 0.2 de los tres.

    Parámetros
    ----------
    n_set_b : int, opcional
        Número de columnas del primer bloque.
    n_cd_vario : int, opcional
        Número de columnas del segundo bloque.
    """

    def __init__(self, n_set_b: int = 18, n_cd_vario: int = 40) -> None:
        self.n_set_b = n_set_b
        self.n_cd_vario = n_cd_vario

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EnsambleOpcionB":
        """Entrena cada submodelo sobre su bloque de columnas de ``X``."""
        idx_cd_fin = self.n_set_b + self.n_cd_vario
        self.et_ = ExtraTreesRegressor(
            n_estimators=300,
            max_depth=3,  # árboles poco profundos: solo hay 24 muestras de entrenamiento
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
        """Combina las predicciones de los tres submodelos (0.5 ET + 0.3 KNN + 0.2 Ridge)."""
        idx_cd_fin = self.n_set_b + self.n_cd_vario
        p_et = self.et_.predict(X[:, : self.n_set_b])
        p_knn = self.knn_.predict(X[:, self.n_set_b : idx_cd_fin])
        p_ridge = self.ridge_.predict(X[:, idx_cd_fin:])
        return 0.50 * p_et + 0.30 * p_knn + 0.20 * p_ridge


class ExtraTreesMedianaL1:
    """ExtraTrees entrenado con criterio L1 que agrega la mediana entre árboles.

    ``ExtraTreesRegressor`` promedia los árboles por defecto; aquí se toma la
    mediana por tamiz de las predicciones individuales, que es menos sensible a
    árboles extremos.

    Parámetros
    ----------
    n_estimators : int, opcional
        Número de árboles.
    max_depth : int, opcional
        Profundidad máxima de cada árbol.
    max_features : float | str, opcional
        Fracción (o regla de scikit-learn) de atributos considerados en cada corte.
    """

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
        """Entrena el bosque con criterio de error absoluto y semilla fija."""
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
        """Mediana de las predicciones de todos los árboles, forma ``(n, 11)``."""
        # preds: (n_arboles, n_filas, 11)
        preds = np.stack([e.predict(X) for e in self.modelo_.estimators_], axis=0)
        return np.median(preds, axis=0)


class YScaledRidge:
    """Regresión Ridge con estandarización tanto de entradas X como de salidas Y.

    Al estandarizar ``y`` por tamiz, la penalización L2 trata por igual a todos los
    tamices aunque tengan varianzas muy distintas (los extremos de la curva casi no
    varían). Es el modelo del envío final (``alpha=100``).

    Parámetros
    ----------
    alpha : float, opcional
        Fuerza de la regularización L2.
    """

    def __init__(self, alpha: float = 100.0) -> None:
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> "YScaledRidge":
        """Ajusta los dos escaladores y el Ridge sobre ``X`` e ``y`` estandarizados."""
        self.x_scaler_ = StandardScaler()
        self.y_scaler_ = StandardScaler()
        Xs = self.x_scaler_.fit_transform(X)
        ys = self.y_scaler_.fit_transform(y)
        self.ridge_ = Ridge(alpha=self.alpha).fit(Xs, ys)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predice en el espacio estandarizado y devuelve las curvas en porcentaje."""
        Xs = self.x_scaler_.transform(X)
        pred = np.asarray(self.ridge_.predict(Xs))
        if pred.ndim == 1:
            pred = pred.reshape(1, -1)
        return self.y_scaler_.inverse_transform(pred)


class RegresionLogisticaEMD:
    """Regresión logística multinomial (softmax -> cumsum * 100) optimizada con EMD.

    Un modelo lineal da 11 logits; la softmax los convierte en la fracción de masa
    en cada intervalo de tamaño, y su suma acumulada (x100) es la curva. Así la
    salida siempre es monótona, está en [0, 100] y termina en 100. Los pesos se
    entrenan con Adam minimizando directamente la EMD de la competencia más una
    penalización L2.

    Parámetros
    ----------
    l2 : float, opcional
        Peso de la penalización L2 sobre la matriz de pesos (no sobre el sesgo).
    lr : float, opcional
        Tasa de aprendizaje de Adam.
    steps : int, opcional
        Número de iteraciones de descenso de gradiente (lote completo).
    """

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
        """Entrena la capa lineal minimizando EMD + L2 sobre todo ``X`` a la vez."""
        torch.manual_seed(SEED)
        self.scaler_ = StandardScaler()
        Xs = torch.tensor(self.scaler_.fit_transform(X), dtype=torch.float32)
        yt = torch.tensor(y[:, :-1], dtype=torch.float32)  # el tamiz de 200 mm no entra en la EMD
        pesos_log = torch.tensor(np.diff(np.log10(SIEVE_DIAMETERS_MM)), dtype=torch.float32)

        # Inicialización: con pesos en cero, el sesgo log(inc) hace que la predicción
        # inicial sea la curva promedio de entrenamiento (salvo el recorte a 1e-4).
        inc = np.clip(np.diff(np.hstack([[0.0], y.mean(axis=0)])) / 100.0, 1e-4, 1.0)
        inc /= inc.sum()

        self.lin_ = nn.Linear(Xs.shape[1], len(SIEVE_DIAMETERS_MM))
        nn.init.zeros_(self.lin_.weight)
        with torch.no_grad():
            self.lin_.bias.copy_(torch.tensor(np.log(inc), dtype=torch.float32))

        opt = torch.optim.Adam(self.lin_.parameters(), lr=self.lr)
        for _ in range(self.steps):
            opt.zero_grad()
            probs = torch.softmax(self.lin_(Xs), dim=1)  # masa por intervalo
            cdf = torch.cumsum(probs, dim=1) * 100.0  # curva acumulada en %
            # Misma fórmula que src.metrica.emd_curvas, en torch para tener gradientes
            emd = torch.mean(torch.sum(torch.abs(yt - cdf[:, :-1]) * pesos_log[None, :], dim=1))
            loss = emd + self.l2 * torch.sum(self.lin_.weight**2)
            loss.backward()
            opt.step()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Devuelve las curvas acumuladas ``(n, 11)`` con el último tamiz fijado en 100."""
        Xs = torch.tensor(self.scaler_.transform(X), dtype=torch.float32)
        with torch.no_grad():
            probs = torch.softmax(self.lin_(Xs), dim=1)
            cdf = (torch.cumsum(probs, dim=1) * 100.0).numpy()
        cdf[:, -1] = 100.0  # corrige el redondeo de punto flotante de la suma acumulada
        return cdf


class EspecialistasPorTamiz:
    """Combina un modelo especialista para tamices finos (<corte) y otro para gruesos (>=corte).

    Ambos modelos se entrenan sobre las 11 salidas, pero de cada uno solo se usan
    las columnas de su rango: las primeras ``corte`` del modelo fino y el resto del
    modelo grueso. El resultado se pasa por :func:`src.metrica.asegurar_curva_valida`
    porque la unión de dos curvas puede no ser monótona.

    Parámetros
    ----------
    modelo_fino : object
        Modelo (con ``fit``/``predict``) para los tamices finos. Siempre recibe las
        primeras ``n_set_b`` columnas de ``X``.
    modelo_grueso : object
        Modelo para los tamices gruesos.
    corte : int, opcional
        Índice del primer tamiz que toma del modelo grueso (6 = desde 2 mm).
    usar_h_grueso : bool, opcional
        Si es ``True``, el modelo grueso recibe las columnas desde ``n_set_b`` en
        adelante; si es ``False``, recibe las mismas que el fino.
    n_set_b : int, opcional
        Número de columnas del primer bloque de ``X``.
    """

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
        """Entrena ambos especialistas con su bloque de columnas de ``X``."""
        Xf = X[:, : self.n_set_b]
        Xg = X[:, self.n_set_b :] if self.usar_h_grueso else X[:, : self.n_set_b]
        self.modelo_fino.fit(Xf, y)
        self.modelo_grueso.fit(Xg, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Une los tamices finos de un modelo con los gruesos del otro y corrige la curva."""
        Xf = X[:, : self.n_set_b]
        Xg = X[:, self.n_set_b :] if self.usar_h_grueso else X[:, : self.n_set_b]
        pf = self.modelo_fino.predict(Xf)
        pg = self.modelo_grueso.predict(Xg)
        combinado = np.hstack([pf[:, : self.corte], pg[:, self.corte :]])
        return asegurar_curva_valida(combinado)


class _BaseGroupInvariantRidge:
    """Base compartida para regresión Ridge por muestra con penalización de invariancia.

    Ajusta la relación lineal sobre la media por ``sample_id`` de ``X_photo`` y
    ``y_photo`` en espacio estandarizado, añadiendo una penalización ``lam_inv``
    sobre las desviaciones entre fotos/cámaras de la misma muestra para reducir la
    sensibilidad al cambio de teléfono.

    Con ``X̄`` (medias por muestra estandarizadas), ``Z̄`` (curvas transformadas y
    estandarizadas) y ``δ_f`` (desviación de la foto ``f`` respecto a la media de su
    muestra ``s``, que tiene ``n_s`` fotos), los pesos ``W`` minimizan::

        ||X̄ W - Z̄||² + alpha ||W||² + lam_inv * sum_f (1 / n_s) ||δ_f W||²

    El último término pide que dos fotos de la misma muestra den casi la misma
    predicción. Tiene solución cerrada:
    ``W = (X̄ᵀX̄ + alpha I + Σ (lam_inv / n_s) δ_fᵀδ_f)⁻¹ X̄ᵀZ̄``.
    No hace falta intercepto porque ``X̄`` y ``Z̄`` están centradas.

    Las subclases solo cambian el espacio de ``y`` sobrescribiendo
    :meth:`_transform_y` y :meth:`_inverse_y` (identidad, logit o probit).

    Parámetros
    ----------
    alpha : float, opcional
        Fuerza de la regularización L2.
    lam_inv : float, opcional
        Peso de la penalización de invariancia entre fotos de la misma muestra
        (0 la desactiva y el modelo queda como un Ridge sobre medias por muestra).

    Atributos
    ---------
    x_scaler_, y_scaler_ : StandardScaler
        Escaladores ajustados sobre las medias por muestra.
    W_ : np.ndarray
        Pesos ``(n_atributos, 11)`` en el espacio estandarizado.
    """

    def __init__(self, alpha: float = 50.0, lam_inv: float = 0.0) -> None:
        self.alpha = alpha
        self.lam_inv = lam_inv

    def _transform_y(self, y: np.ndarray) -> np.ndarray:
        """Lleva las curvas en % al espacio donde se ajusta el Ridge (aquí: identidad)."""
        return y

    def _inverse_y(self, z: np.ndarray) -> np.ndarray:
        """Inversa de :meth:`_transform_y`: devuelve las predicciones a % (aquí: identidad)."""
        return z

    def fit(
        self,
        X_photo: np.ndarray,
        y_photo: np.ndarray,
        sample_ids: np.ndarray,
    ) -> "_BaseGroupInvariantRidge":
        """Entrena sobre medias por muestra más regularización intra-muestra.

        Parámetros
        ----------
        X_photo : np.ndarray
            Atributos por foto ``(n_fotos, n_atributos)``.
        y_photo : np.ndarray
            Curvas por foto ``(n_fotos, 11)``; todas las fotos de una muestra comparten curva.
        sample_ids : np.ndarray
            ``sample_id`` de cada foto ``(n_fotos,)``.

        Devuelve
        --------
        _BaseGroupInvariantRidge
            El propio modelo entrenado.
        """
        sids_arr = np.asarray(sample_ids)
        # Media de los atributos de las fotos de cada muestra -> X̄ (una fila por muestra)
        df_x = pd.DataFrame(X_photo)
        df_x["__sid"] = sids_arr
        s_means = df_x.groupby("__sid").mean()
        sids_u = s_means.index.to_numpy()
        X_bar = s_means.to_numpy(dtype=np.float64)

        # Curva de cada muestra (es la misma en todas sus fotos), en el mismo orden que X̄
        df_y = pd.DataFrame(y_photo)
        df_y["__sid"] = sids_arr
        Y_bar = df_y.groupby("__sid").first().loc[sids_u].to_numpy(dtype=np.float64)

        # Estandarización de X̄ y de Y en el espacio transformado (identidad/logit/probit)
        self.x_scaler_ = StandardScaler().fit(X_bar)
        Xs_bar = self.x_scaler_.transform(X_bar)
        Z_bar = self._transform_y(Y_bar)
        self.y_scaler_ = StandardScaler().fit(Z_bar)
        Zs_bar = self.y_scaler_.transform(Z_bar)

        # Matriz del sistema normal de Ridge: X̄ᵀX̄ + alpha·I
        A = Xs_bar.T @ Xs_bar + self.alpha * np.eye(Xs_bar.shape[1])
        if self.lam_inv > 0.0:
            # δ_f = foto estandarizada - media estandarizada de su muestra
            Xs_photo = self.x_scaler_.transform(X_photo)
            sid_to_row = {s: i for i, s in enumerate(sids_u)}
            bar_por_foto = np.asarray([Xs_bar[sid_to_row[s]] for s in sids_arr], dtype=np.float64)
            deltas = Xs_photo - bar_por_foto
            # Peso lam_inv / n_s: cada muestra aporta lo mismo sin importar cuántas fotos tenga
            conteos = np.asarray([np.sum(sids_arr == s) for s in sids_arr], dtype=np.float64)
            wd = deltas * np.sqrt(self.lam_inv / conteos)[:, None]
            A = A + wd.T @ wd

        # Solución cerrada W = A⁻¹ X̄ᵀZ̄ (solve es más estable que invertir A)
        self.W_ = np.linalg.solve(A, Xs_bar.T @ Zs_bar)
        return self

    def predict_group(self, X_group: np.ndarray) -> np.ndarray:
        """Predice una curva ``(11,)`` promediando los atributos de las fotos del grupo.

        La salida está en % pero no se corrige a curva válida; eso lo hacen los
        ensambles o quien llame con :func:`src.metrica.asegurar_curva_valida`.
        """
        xm = np.mean(np.asarray(X_group, dtype=np.float64), axis=0, keepdims=True)
        xms = self.x_scaler_.transform(xm)
        zp = self.y_scaler_.inverse_transform(xms @ self.W_)
        return np.asarray(self._inverse_y(zp), dtype=np.float64)[0]

    def predict_groups(
        self,
        X_photo: np.ndarray,
        sample_ids: np.ndarray,
        orden_ids: list[str] | np.ndarray,
    ) -> np.ndarray:
        """Predice curvas ``(n_muestras, 11)`` en el orden exacto de ``orden_ids``.

        Parámetros
        ----------
        X_photo : np.ndarray
            Atributos por foto.
        sample_ids : np.ndarray
            ``sample_id`` de cada foto de ``X_photo``.
        orden_ids : list[str] | np.ndarray
            Muestras a predecir, en el orden deseado (p. ej. el de ``sample_submission.csv``).
        """
        sids_arr = np.asarray(sample_ids)
        return np.asarray(
            [self.predict_group(X_photo[sids_arr == sid]) for sid in orden_ids],
            dtype=np.float64,
        )


class SampleYScaledRidge(_BaseGroupInvariantRidge):
    """Regresión Ridge por muestra con estandarización de X e Y e invariancia intra-muestra.

    Parámetros
    ----------
    alpha : float, opcional
        Fuerza de la regularización L2.
    lam_inv : float, opcional
        Peso de la penalización contra variación entre fotos/cámaras de la misma muestra.
    """

    def __init__(self, alpha: float = 50.0, lam_inv: float = 0.0) -> None:
        super().__init__(alpha=alpha, lam_inv=lam_inv)


class LogitYScaledRidge(_BaseGroupInvariantRidge):
    """Ridge por muestra en espacio logit de las curvas acumuladas ``[0, 100]``.

    Transforma ``y`` mediante ``log(p / (1 - p))`` antes de estandarizar, evitando
    predicciones lineales desbordadas en los extremos ``0%`` y ``100%``.

    Parámetros
    ----------
    alpha : float, opcional
        Fuerza de la regularización L2.
    lam_inv : float, opcional
        Peso de la penalización contra variación intra-muestra.
    eps : float, opcional
        Recorte mínimo en puntos porcentuales para definir el logit en los bordes.
    """

    def __init__(
        self,
        alpha: float = 80.0,
        lam_inv: float = 1.0,
        eps: float = 0.5,
    ) -> None:
        super().__init__(alpha=alpha, lam_inv=lam_inv)
        self.eps = eps

    def _transform_y(self, y: np.ndarray) -> np.ndarray:
        """% -> logit, recortando a ``[eps, 100 - eps]`` para evitar ±infinito."""
        p = np.clip(y, self.eps, 100.0 - self.eps) / 100.0
        return np.log(p / (1.0 - p))

    def _inverse_y(self, z: np.ndarray) -> np.ndarray:
        """Logit -> % con la sigmoide; el recorte a ±20 evita desbordes en ``exp``."""
        return 100.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


class ProbitYScaledRidge(_BaseGroupInvariantRidge):
    """Ridge por muestra en espacio probit (ley log-normal de granulometría).

    Transforma ``y`` mediante la inversa de la normal estándar ``ndtri(p)`` con
    ``p = clip(y, eps, 100 - eps) / 100`` antes de estandarizar. Sus colas más
    ligeras que el logit reducen el arrastre de finos en gravas gruesas y saturan
    con suavidad hacia ``100%`` en arenas limpias.

    Parámetros
    ----------
    alpha : float, opcional
        Fuerza de la regularización L2.
    lam_inv : float, opcional
        Peso de la penalización contra variación intra-muestra.
    eps : float, opcional
        Recorte mínimo en puntos porcentuales en los bordes ``[0, 100]``.
    """

    def __init__(
        self,
        alpha: float = 70.0,
        lam_inv: float = 0.0,
        eps: float = 0.25,
    ) -> None:
        super().__init__(alpha=alpha, lam_inv=lam_inv)
        self.eps = eps

    def _transform_y(self, y: np.ndarray) -> np.ndarray:
        """% -> probit (cuantil de la normal estándar), recortando a ``[eps, 100 - eps]``."""
        p = np.clip(y, self.eps, 100.0 - self.eps) / 100.0
        return ndtri(p)

    def _inverse_y(self, z: np.ndarray) -> np.ndarray:
        """Probit -> % con la CDF normal; fuera de ±8 la CDF ya vale 0 o 1."""
        return ndtr(np.clip(z, -8.0, 8.0)) * 100.0


class EnsambleCleanHC3:
    """Ensamble flexible por muestra sobre ``HC_clean`` (``Set B (18) + CleanCLAHE (46)``).

    Combina mediante promedio ponderado cualquier subconjunto de:
    1. ``LogitYScaledRidge`` sobre las 64 columnas.
    2. ``SampleYScaledRidge`` sobre las 64 columnas.
    3. ``ProbitYScaledRidge`` sobre las 64 columnas.
    4. ``ExtraTreesRegressor(L1, d=3)`` sobre ``Set B`` (primeras ``n_set_b`` cols).

    Parámetros
    ----------
    w_logit, w_yr, w_et, w_probit : float, opcional
        Pesos de cada familia en el promedio ponderado final.
    alpha_logit, lam_inv_logit : float, opcional
        Hiperparámetros de ``LogitYScaledRidge``.
    alpha_yr : float, opcional
        Regularización L2 de ``SampleYScaledRidge``.
    n_set_b : int, opcional
        Número de columnas iniciales correspondientes al bloque ``Set B``.
    alpha_probit, lam_inv_probit, eps_probit : float, opcional
        Hiperparámetros de ``ProbitYScaledRidge``.
    usar_rtl : bool, opcional
        Si es ``True``, aplica :func:`src.metrica.asegurar_curva_valida_rtl`
        (monotonía de derecha a izquierda). Por defecto ``False``.

    Las componentes con peso 0 no se entrenan. Los pesos no se normalizan: deben
    sumar 1 para que la curva combinada siga en porcentaje.
    """

    def __init__(
        self,
        w_logit: float = 0.50,
        w_yr: float = 0.30,
        w_et: float = 0.20,
        alpha_logit: float = 80.0,
        lam_inv_logit: float = 1.0,
        alpha_yr: float = 50.0,
        n_set_b: int = 18,
        w_probit: float = 0.0,
        alpha_probit: float = 70.0,
        lam_inv_probit: float = 0.0,
        eps_probit: float = 0.25,
        usar_rtl: bool = False,
    ) -> None:
        self.w_logit = w_logit
        self.w_yr = w_yr
        self.w_et = w_et
        self.alpha_logit = alpha_logit
        self.lam_inv_logit = lam_inv_logit
        self.alpha_yr = alpha_yr
        self.n_set_b = n_set_b
        self.w_probit = w_probit
        self.alpha_probit = alpha_probit
        self.lam_inv_probit = lam_inv_probit
        self.eps_probit = eps_probit
        self.usar_rtl = usar_rtl

    def fit_con_grupos(
        self,
        X_photo: np.ndarray,
        y_photo: np.ndarray,
        sample_ids: np.ndarray,
    ) -> "EnsambleCleanHC3":
        """Entrena las componentes activas del ensamble sobre atributos por foto.

        Los tres Ridge entrenan sobre medias por muestra (ver
        :class:`_BaseGroupInvariantRidge`); ExtraTrees entrena por foto sobre las
        primeras ``n_set_b`` columnas.

        Parámetros
        ----------
        X_photo : np.ndarray
            Atributos por foto ``(n_fotos, n_atributos)``.
        y_photo : np.ndarray
            Curvas por foto ``(n_fotos, 11)``.
        sample_ids : np.ndarray
            ``sample_id`` de cada foto.

        Devuelve
        --------
        EnsambleCleanHC3
            El propio ensamble; las componentes inactivas quedan en ``None``.
        """
        self.m_logit_ = (
            LogitYScaledRidge(alpha=self.alpha_logit, lam_inv=self.lam_inv_logit).fit(
                X_photo, y_photo, sample_ids
            )
            if self.w_logit > 0.0
            else None
        )
        self.m_yr_ = (
            SampleYScaledRidge(alpha=self.alpha_yr, lam_inv=0.0).fit(
                X_photo, y_photo, sample_ids
            )
            if self.w_yr > 0.0
            else None
        )
        self.m_probit_ = (
            ProbitYScaledRidge(
                alpha=self.alpha_probit,
                lam_inv=self.lam_inv_probit,
                eps=self.eps_probit,
            ).fit(X_photo, y_photo, sample_ids)
            if self.w_probit > 0.0
            else None
        )
        self.m_et_ = (
            ExtraTreesRegressor(
                n_estimators=300,
                max_depth=3,
                criterion="absolute_error",
                random_state=SEED,
                n_jobs=-1,
            ).fit(X_photo[:, : self.n_set_b], y_photo)
            if self.w_et > 0.0
            else None
        )
        return self

    def predecir_muestras(
        self,
        X_photo: np.ndarray,
        sample_ids: np.ndarray,
        orden_ids: list[str] | np.ndarray,
    ) -> np.ndarray:
        """Predice curvas granulométricas válidas ``(n_muestras, 11)`` por muestra.

        Parámetros
        ----------
        X_photo : np.ndarray
            Atributos por foto.
        sample_ids : np.ndarray
            ``sample_id`` de cada foto de ``X_photo``.
        orden_ids : list[str] | np.ndarray
            Muestras a predecir, en el orden de las filas de salida.
        """
        sids_arr = np.asarray(sample_ids)
        preds = []
        for sid in orden_ids:
            # Suma ponderada de las componentes activas para las fotos de esta muestra
            mask = sids_arr == sid
            Xg = X_photo[mask]
            curva = np.zeros(len(SIEVE_DIAMETERS_MM), dtype=np.float64)
            if self.m_logit_ is not None:
                curva += self.w_logit * self.m_logit_.predict_group(Xg)
            if self.m_yr_ is not None:
                curva += self.w_yr * self.m_yr_.predict_group(Xg)
            if self.m_probit_ is not None:
                curva += self.w_probit * self.m_probit_.predict_group(Xg)
            if self.m_et_ is not None:
                # ExtraTrees predice por foto: se promedian sus fotos
                pred_et = np.mean(self.m_et_.predict(Xg[:, : self.n_set_b]), axis=0)
                curva += self.w_et * pred_et
            preds.append(curva)
        matriz = np.asarray(preds, dtype=np.float64)
        return asegurar_curva_valida_rtl(matriz) if self.usar_rtl else asegurar_curva_valida(matriz)


class EspecialistaGradualProbitYR:
    """Combina linealidad pura en tamices finos con mezcla sigmoidal en tamices gruesos.

    En tamices sub-píxel ``<= 0.063 mm`` prioriza ``SampleYScaledRidge`` (``75%``)
    para no inflar colas finas en rocas gruesas; hacia tamices visibles ``>= 2 mm``
    transiciona gradualmente a ``85%–100%`` del promedio ``0.5 Probit + 0.5 Logit``,
    aplicando finalmente monotonía de derecha a izquierda (:func:`asegurar_curva_valida_rtl`).

    Parámetros
    ----------
    alpha_yr : float, opcional
        Regularización L2 de ``SampleYScaledRidge``.
    alpha_probit : float, opcional
        Regularización L2 de ``ProbitYScaledRidge``.
    alpha_logit : float, opcional
        Regularización L2 de ``LogitYScaledRidge``.
    """

    # Peso de la rama 0.5 Probit + 0.5 Logit en cada tamiz (0.002 mm ... 200 mm);
    # SampleYScaledRidge recibe 1 - peso. Los tamices 0.002–0.063 mm usan 0.25.
    PESOS_SIGMOIDE = np.array(
        [0.25, 0.25, 0.25, 0.25, 0.45, 0.65, 0.85, 0.90, 0.95, 1.00, 1.00],
        dtype=np.float64,
    )

    def __init__(
        self,
        alpha_yr: float = 45.0,
        alpha_probit: float = 65.0,
        alpha_logit: float = 55.0,
    ) -> None:
        self.alpha_yr = alpha_yr
        self.alpha_probit = alpha_probit
        self.alpha_logit = alpha_logit

    def fit_con_grupos(
        self,
        X_photo: np.ndarray,
        y_photo: np.ndarray,
        sample_ids: np.ndarray,
    ) -> "EspecialistaGradualProbitYR":
        """Entrena las ramas ``SampleYScaledRidge``, ``ProbitYScaledRidge`` y ``LogitYScaledRidge``.

        Las tres sin penalización de invariancia (``lam_inv=0``). Recibe los mismos
        argumentos que :meth:`EnsambleCleanHC3.fit_con_grupos` y devuelve el propio modelo.
        """
        self.m_yr_ = SampleYScaledRidge(alpha=self.alpha_yr, lam_inv=0.0).fit(
            X_photo, y_photo, sample_ids
        )
        self.m_probit_ = ProbitYScaledRidge(alpha=self.alpha_probit, lam_inv=0.0, eps=0.25).fit(
            X_photo, y_photo, sample_ids
        )
        self.m_logit_ = LogitYScaledRidge(alpha=self.alpha_logit, lam_inv=0.0, eps=0.5).fit(
            X_photo, y_photo, sample_ids
        )
        return self

    def predecir_muestras(
        self,
        X_photo: np.ndarray,
        sample_ids: np.ndarray,
        orden_ids: list[str] | np.ndarray,
    ) -> np.ndarray:
        """Mezcla por tamiz con ``PESOS_SIGMOIDE`` y aplica ``asegurar_curva_valida_rtl``.

        Recibe los mismos argumentos que :meth:`EnsambleCleanHC3.predecir_muestras`
        y devuelve curvas válidas ``(len(orden_ids), 11)``.
        """
        sids_arr = np.asarray(sample_ids)
        w_sig = self.PESOS_SIGMOIDE
        w_yr = 1.0 - w_sig
        preds = []
        for sid in orden_ids:
            Xg = X_photo[sids_arr == sid]
            p_yr = self.m_yr_.predict_group(Xg)
            p_sig = 0.5 * self.m_probit_.predict_group(Xg) + 0.5 * self.m_logit_.predict_group(Xg)
            preds.append(w_sig * p_sig + w_yr * p_yr)
        return asegurar_curva_valida_rtl(np.asarray(preds, dtype=np.float64))
