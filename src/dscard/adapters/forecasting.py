"""ForecastingAdapter (SPEC §9): forecasting multiserie con mlforecast y statsforecast.

Claves de las predicciones: `unique_id` (concatenación de `id_cols`), `ds` y `cutoff`
(último período visto al predecir). Columnas: `fold`, `y`, `y_hat` y, en el subtipo
probabilístico, `y_lo`/`y_hi` (intervalo del 80 %).

Exógenas:
- las de `known_in_future` entran como features dinámicas del período a predecir;
- el resto entra solo con rezago igual al horizonte (`<col>_lag<h>`), así su valor en el
  período a predecir ya se conocía al momento de predecir;
- las `static_features` entran como estáticas de la serie.
Las columnas categóricas se codifican como enteros (mapeo sin usar el target).
"""

from __future__ import annotations

import os
import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd

from dscard import metrics as M
from dscard.adapters.base import ModelSpec, Predictions, Split, SplitPlan
from dscard.card import Card, Issue
from dscard.schemas import FeaturesReport, Finding

UID, DS, Y = "unique_id", "ds", "y"
SEASON = {"D": 7, "W": 52, "M": 12}
LAG_SETS: dict[str, dict[str, list[int]]] = {
    "D": {"short": [1, 2, 3, 7], "medium": [1, 2, 3, 7, 14, 28], "long": [1, 7, 14, 28, 56, 364]},
    "W": {"short": [1, 2, 4], "medium": [1, 2, 4, 8, 13], "long": [1, 2, 4, 13, 26, 52]},
    "M": {"short": [1, 2, 3], "medium": [1, 2, 3, 6, 12], "long": [1, 3, 6, 12, 24]},
}
ROLLING = {"D": [7, 28], "W": [4, 13], "M": [3, 12]}
DATE_FEATURES = {"D": ["dayofweek", "day", "month"], "W": ["week", "month"], "M": ["month"]}
ML_MODELS = ("lightgbm", "xgboost", "catboost", "ridge")
SEGMENT_ADI, SEGMENT_CV2 = 1.32, 0.49
INTERMITTENT = {"intermitente", "irregular", "sin_demanda"}


def demand_segments(df: pd.DataFrame) -> pd.Series:
    """Clasificación Syntetos-Boylan por serie: suave, errática, intermitente o irregular."""

    def classify(y: pd.Series) -> str:
        nonzero = y[y > 0]
        if nonzero.empty:
            return "sin_demanda"
        adi = len(y) / len(nonzero)
        mean = nonzero.mean()
        cv2 = (nonzero.std(ddof=0) / mean) ** 2 if mean else 0.0
        if adi < SEGMENT_ADI:
            return "suave" if cv2 < SEGMENT_CV2 else "erratica"
        return "intermitente" if cv2 < SEGMENT_CV2 else "irregular"

    return df.groupby(UID, observed=True)[Y].apply(classify).rename("segment")


def resolve_freq(dates: pd.Series, freq: str) -> str:
    """Alias de pandas para la frecuencia del card, anclado a los datos."""
    if freq == "W":
        day = pd.Timestamp(dates.min()).day_name()[:3].upper()
        return f"W-{day}"
    if freq == "M":
        return "MS" if (pd.to_datetime(dates).dt.day == 1).all() else "ME"
    return "D"


class ForecastingAdapter:
    name = "forecasting"
    kind: Literal["supervised"] = "supervised"

    def __init__(self, card: Card):
        self.card = card
        t = card.task
        assert t.horizon and t.time_col and t.freq
        self.h: int = t.horizon
        self.freq_code: str = t.freq
        self.season = SEASON[t.freq]
        self.seed = card.constraints.seed
        self.n_jobs = max(1, min(os.cpu_count() or 1, 8))
        self.data: pd.DataFrame | None = None
        self._full: pd.DataFrame | None = None
        self.freq: str = "D"
        self.segments: pd.Series | None = None
        self.nonnegative = True
        self._baseline_cache: dict[tuple[pd.Timestamp, pd.Timestamp], pd.DataFrame] = {}
        self.labels: dict[str, list[str]] = {}  # códigos → etiquetas de las categóricas
        self.max_lag: int | None = None
        d = card.data
        self.future_exog = [c for c in d.exogenous if c in d.known_in_future]
        self.lagged_exog = {
            c: f"{c}_lag{self.h}" for c in d.exogenous if c not in d.known_in_future
        }
        self.static = list(d.static_features)
        self.extra = list(card.features.extra)

    # ------------------------------------------------------------------ preparación

    def validate_card(self, card: Card) -> list[Issue]:
        return []

    def to_long(self, df: pd.DataFrame) -> pd.DataFrame:
        t = self.card.task
        out = pd.DataFrame(
            {
                UID: df[t.id_cols].astype(str).agg("|".join, axis=1),
                DS: pd.to_datetime(df[t.time_col]),
                Y: pd.to_numeric(df[t.target], errors="coerce"),
            }
        )
        cs = self.card.business.current_solution
        cols = [*self.future_exog, *self.lagged_exog, *self.static, *self.extra]
        if cs and cs.predictions_col:
            cols.append(cs.predictions_col)
        for c in dict.fromkeys(cols):
            out[c] = df[c].values
        return out

    def prepare(self, df: pd.DataFrame) -> None:
        data = self.to_long(df).sort_values([UID, DS], kind="stable").reset_index(drop=True)
        cs = self.card.business.current_solution
        pred_col = cs.predictions_col if cs else None
        for c in [*self.future_exog, *self.lagged_exog, *self.static, *self.extra]:
            if c == pred_col:
                continue
            if not pd.api.types.is_numeric_dtype(data[c]) or pd.api.types.is_bool_dtype(data[c]):
                codes, uniques = pd.factorize(data[c].astype("string"), sort=True)
                data[c] = codes.astype("int32")  # NaN → -1
                self.labels[c] = [str(u) for u in uniques]
        for c, lagged in self.lagged_exog.items():
            data[lagged] = data.groupby(UID, observed=True)[c].shift(self.h)
            data = data.drop(columns=c)
        self.freq = resolve_freq(data[DS], self.freq_code)
        self.nonnegative = bool((data[Y].dropna() >= 0).all())
        # un rezago no puede comerse la historia: como máximo la mitad de la serie más corta
        lengths = data.groupby(UID, observed=True)[DS].count()
        self.max_lag = max(1, int(lengths.min()) // 2)
        self._full = data
        self.data = data
        self._baseline_cache.clear()

    def use_sample(self, n_series: int | None) -> None:
        """Restringe los datos a una muestra de series (para la búsqueda, §7 data.sample)."""
        assert self._full is not None
        self._baseline_cache.clear()
        if not n_series:
            self.data = self._full
            return
        ids = self._full[UID].drop_duplicates()
        if len(ids) <= n_series:
            self.data = self._full
            return
        keep = ids.sample(n=n_series, random_state=self.seed)
        self.data = self._full[self._full[UID].isin(keep)].reset_index(drop=True)

    @property
    def feature_columns(self) -> list[str]:
        return [*self.future_exog, *self.lagged_exog.values(), *self.static, *self.extra]

    # ------------------------------------------------------------------ auditoría y EDA

    def audit(self, df: pd.DataFrame) -> list[Finding]:
        t = self.card.task
        findings: list[Finding] = []
        dates = pd.to_datetime(df[t.time_col], errors="coerce")
        if dates.isna().any():
            findings.append(
                Finding(
                    code="bad_type",
                    level="blocking",
                    message=f"{t.time_col} tiene valores que no son fechas",
                    columns=[t.time_col],
                    count=int(dates.isna().sum()),
                )
            )
            return findings
        keys = [*t.id_cols, t.time_col]
        dup = int(df.duplicated(subset=keys).sum())
        if dup:
            findings.append(
                Finding(
                    code="duplicate_keys",
                    level="blocking",
                    message=f"{dup} filas repiten id_cols + time_col",
                    columns=keys,
                    count=dup,
                )
            )
        uid = df[t.id_cols].astype(str).agg("|".join, axis=1)
        frame = pd.DataFrame({UID: uid.values, DS: dates.values})
        unordered = frame.groupby(UID, sort=False)[DS].apply(
            lambda s: not s.is_monotonic_increasing
        )
        if unordered.any():
            findings.append(
                Finding(
                    code="dates_unordered",
                    level="warning",
                    message=f"{int(unordered.sum())} series tienen fechas fuera de orden",
                    columns=[t.time_col],
                    count=int(unordered.sum()),
                )
            )
        freq = resolve_freq(frame[DS], self.freq_code)
        frame = frame.drop_duplicates().sort_values([UID, DS])
        spans = frame.groupby(UID)[DS].agg(["min", "max", "count"])
        expected = spans.apply(lambda r: len(pd.date_range(r["min"], r["max"], freq=freq)), axis=1)
        gaps = int((expected > spans["count"]).sum())
        if gaps:
            findings.append(
                Finding(
                    code="frequency_gaps",
                    level="warning",
                    message=f"{gaps} series tienen saltos respecto de la frecuencia {freq}",
                    columns=[t.time_col],
                    count=gaps,
                )
            )
        short = int((spans["count"] < 2 * self.h).sum())
        if short:
            findings.append(
                Finding(
                    code="short_series",
                    level="warning",
                    message=f"{short} series tienen menos de 2 × horizonte ({2 * self.h}) "
                    "períodos de historia",
                    count=short,
                )
            )
        return findings

    def eda(self, df: pd.DataFrame) -> dict[str, Any]:
        long = self.to_long(df)
        seg = demand_segments(long)
        shares = seg.value_counts(normalize=True).round(4).to_dict()
        self.segments = seg
        return {
            "n_series": int(long[UID].nunique()),
            "period_start": str(long[DS].min().date()),
            "period_end": str(long[DS].max().date()),
            "demand_segments": {str(k): float(v) for k, v in shares.items()},
            "segments_table": seg.reset_index(),
        }

    # ------------------------------------------------------------------ splits

    def make_splits(self, df: pd.DataFrame | None, card: Card) -> SplitPlan:
        data = self._full if df is None else self.to_long(df)
        assert data is not None
        periods = sorted(pd.to_datetime(data[DS]).unique())
        v = card.validation
        assert v.holdout is not None
        n, hold = len(periods), int(v.holdout.size)
        dev_n = n - hold
        step = v.step or self.h
        n_splits = 1 if v.scheme == "time_split" else v.n_splits
        folds = []
        for k in range(n_splits):
            start = dev_n - self.h - step * (n_splits - 1 - k)
            if start < 1:
                raise ValueError("la historia no alcanza para las ventanas de CV y el holdout")
            folds.append(
                Split(
                    fold=k,
                    train_end=periods[start - 1],
                    valid_start=periods[start],
                    valid_end=periods[start + self.h - 1],
                )
            )
        holdout = Split(
            fold="holdout",
            train_end=periods[dev_n - 1],
            valid_start=periods[dev_n],
            valid_end=periods[n - 1],
        )
        return SplitPlan(v.scheme or "rolling_origin", folds, holdout, n, periods)

    # ------------------------------------------------------------------ features

    def lags_for(self, params: dict[str, Any]) -> list[int]:
        cfg = self.card.features.lags
        lags = (
            list(cfg)
            if cfg != "auto"
            else LAG_SETS[self.freq_code][params.get("lag_set", "medium")]
        )
        if cfg == "auto" and self.max_lag:
            lags = [lag for lag in lags if lag <= self.max_lag] or [1]
        return lags

    def rolling_for(self, params: dict[str, Any]) -> list[int]:
        cfg = self.card.features.rolling
        if cfg != "auto":
            return list(cfg)
        return ROLLING[self.freq_code] if params.get("rolling", True) else []

    def date_features(self) -> list[str]:
        return DATE_FEATURES[self.freq_code] if self.card.features.calendar else []

    def build_features(self, df: pd.DataFrame | None, card: Card, fit_idx: Any) -> FeaturesReport:
        """mlforecast construye las features dentro de cada ajuste; acá solo se describen."""
        f = card.features
        return FeaturesReport(
            lags=f.lags if f.lags == "auto" else list(f.lags),
            rolling=f.rolling if f.rolling == "auto" else list(f.rolling),
            calendar=self.date_features(),
            future_exogenous=self.future_exog,
            lagged_exogenous={c: self.h for c in self.lagged_exog},
            static=self.static,
            extra=self.extra,
        )

    # ------------------------------------------------------------------ modelos

    def baselines(self, card: Card) -> list[ModelSpec]:
        specs = [
            ModelSpec("naive", "baseline"),
            ModelSpec("seasonal_naive", "baseline"),
            ModelSpec("auto_ets", "baseline"),
        ]
        seg = self.segments
        if seg is None and self.data is not None:
            seg = self.segments = demand_segments(self.data)
        if seg is not None and seg.isin(INTERMITTENT).any():
            specs += [
                ModelSpec("croston_optimized", "baseline"),
                ModelSpec("adida", "baseline"),
                ModelSpec("imapa", "baseline"),
            ]
        cs = card.business.current_solution
        if cs and (cs.predictions_col or cs.rule):
            specs.append(ModelSpec("current_solution", "current_solution"))
        return specs

    def candidate_models(self, card: Card) -> list[ModelSpec]:
        models = ML_MODELS if card.search.models == "auto" else card.search.models
        if card.constraints.interpretability == "high":
            models = [m for m in models if m == "ridge"]
        if card.metrics.primary == "pinball":
            models = [m for m in models if m != "ridge"]  # sin objetivo cuantil
        unknown = set(models) - set(ML_MODELS)
        if unknown:
            raise ValueError(f"modelos desconocidos: {sorted(unknown)}; opciones: {ML_MODELS}")
        return [ModelSpec(m, "ml") for m in models]

    def search_space(self, model: str, trial: Any) -> dict[str, Any]:
        p: dict[str, Any] = {}
        if self.card.features.lags == "auto":
            p["lag_set"] = trial.suggest_categorical("lag_set", ["short", "medium", "long"])
        if self.card.features.rolling == "auto":
            p["rolling"] = trial.suggest_categorical("rolling", [True, False])
        quantile = self.card.metrics.primary == "pinball"
        if model in {"lightgbm", "xgboost", "catboost"} and self.nonnegative and not quantile:
            # demanda no negativa y con ceros: la pérdida tweedie suele ganarle a L2
            p["objective"] = trial.suggest_categorical("objective", ["l2", "tweedie"])
        if model == "lightgbm":
            p |= {
                "n_estimators": trial.suggest_int("n_estimators", 50, 600, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 8, 256, log=True),
                "min_child_samples": trial.suggest_int("min_child_samples", 5, 100, log=True),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            }
        elif model == "xgboost":
            p |= {
                "n_estimators": trial.suggest_int("n_estimators", 50, 600, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "max_depth": trial.suggest_int("max_depth", 3, 10),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 50.0, log=True),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            }
        elif model == "catboost":
            p |= {
                "iterations": trial.suggest_int("iterations", 50, 600, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
                "depth": trial.suggest_int("depth", 4, 8),
                "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1e-2, 10.0, log=True),
            }
        elif model == "ridge":
            p["alpha"] = trial.suggest_float("alpha", 1e-3, 100.0, log=True)
        return p

    def default_params(self, model: str) -> dict[str, Any]:
        return {
            "lightgbm": {"n_estimators": 200, "learning_rate": 0.05, "num_leaves": 31},
            "xgboost": {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 6},
            "catboost": {"iterations": 200, "learning_rate": 0.05, "depth": 6},
            "ridge": {"alpha": 1.0},
        }.get(model, {})

    def make_estimator(self, model: str, params: dict[str, Any]) -> Any:
        hp = {k: v for k, v in params.items() if k not in {"lag_set", "rolling", "objective"}}
        q = self.card.metrics.quantile if self.card.metrics.primary == "pinball" else None
        tweedie = params.get("objective") == "tweedie" and not q
        if model == "lightgbm":
            from lightgbm import LGBMRegressor

            extra = {"objective": "quantile", "alpha": q} if q else {}
            if tweedie:
                extra = {"objective": "tweedie"}
            return LGBMRegressor(
                random_state=self.seed,
                deterministic=True,
                force_row_wise=True,
                n_jobs=self.n_jobs,
                verbosity=-1,
                **extra,
                **hp,
            )
        if model == "xgboost":
            from xgboost import XGBRegressor

            extra = {"objective": "reg:quantileerror", "quantile_alpha": q} if q else {}
            if tweedie:
                extra = {"objective": "reg:tweedie"}
            return XGBRegressor(
                random_state=self.seed, n_jobs=self.n_jobs, tree_method="hist", **extra, **hp
            )
        if model == "catboost":
            from catboost import CatBoostRegressor

            extra = {"loss_function": f"Quantile:alpha={q}"} if q else {}
            if tweedie:
                extra = {"loss_function": "Tweedie:variance_power=1.5"}
            return CatBoostRegressor(
                random_seed=self.seed,
                thread_count=self.n_jobs,
                verbose=0,
                allow_writing_files=False,
                **extra,
                **hp,
            )
        if model == "ridge":
            from sklearn.impute import SimpleImputer
            from sklearn.linear_model import Ridge
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            return make_pipeline(SimpleImputer(), StandardScaler(), Ridge(**hp))
        if model == "flaml":
            from flaml import AutoML

            return _FlamlRegressor(AutoML, seconds=params["seconds"], seed=self.seed)
        raise ValueError(f"modelo desconocido: {model}")

    def mlforecast(self, model: str, params: dict[str, Any]) -> Any:
        from mlforecast import MLForecast
        from mlforecast.lag_transforms import RollingMean

        rolling = self.rolling_for(params)
        return MLForecast(
            models={model: self.make_estimator(model, params)},
            freq=self.freq,
            lags=self.lags_for(params),
            lag_transforms={1: [RollingMean(window_size=w) for w in rolling]} if rolling else None,
            date_features=self.date_features(),
            num_threads=1,
        )

    # ------------------------------------------------------------------ ajuste

    def _origins(self, split: Split) -> list[tuple[pd.Timestamp, list[pd.Timestamp]]]:
        """Orígenes de pronóstico dentro de la ventana de validación (de a `horizon`)."""
        assert self.data is not None
        periods = sorted(self._full[DS].unique()) if self._full is not None else []
        window = [p for p in periods if split.valid_start <= p <= split.valid_end]
        out = []
        for i in range(0, len(window), self.h):
            chunk = window[i : i + self.h]
            cutoff = split.train_end if i == 0 else window[i - 1]
            out.append((pd.Timestamp(cutoff), [pd.Timestamp(p) for p in chunk]))
        return out

    def _future_frame(self, dates: list[pd.Timestamp]) -> pd.DataFrame:
        assert self.data is not None
        ids = self.data[UID].drop_duplicates()
        grid = pd.MultiIndex.from_product([ids, dates], names=[UID, DS]).to_frame(index=False)
        dyn = [*self.future_exog, *self.lagged_exog.values(), *self.extra]
        known = self.data[[UID, DS, Y, *dyn]]
        return grid.merge(known, on=[UID, DS], how="left")

    def fit_predict(self, spec: ModelSpec, params: dict[str, Any], split: Split) -> Predictions:
        assert self.data is not None
        parts = []
        for cutoff, dates in self._origins(split):
            if spec.kind in {"baseline", "current_solution"}:
                pred = self._baseline_predict(spec.name, cutoff, dates)
            else:
                pred = self._ml_predict(spec.name, params, cutoff, dates)
            pred["cutoff"] = cutoff
            parts.append(pred)
        out = pd.concat(parts, ignore_index=True)
        out["fold"] = split.fold
        if self.nonnegative:
            for c in ("y_hat", "y_lo", "y_hi"):
                if c in out:
                    out[c] = out[c].clip(lower=0)
        return out.dropna(subset=[Y]).reset_index(drop=True)

    def _ml_predict(
        self, model: str, params: dict[str, Any], cutoff: pd.Timestamp, dates: list[pd.Timestamp]
    ) -> pd.DataFrame:
        assert self.data is not None
        train = self.data[self.data[DS] <= cutoff].dropna(subset=[Y])
        cols = [UID, DS, Y, *self.feature_columns]
        fcst = self.mlforecast(model, params)
        probabilistic = self.card.task.subtype == "probabilistic"
        kw: dict[str, Any] = {}
        if probabilistic:
            from mlforecast.utils import PredictionIntervals

            kw["prediction_intervals"] = PredictionIntervals(n_windows=2, h=len(dates))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fcst.fit(train[cols], static_features=self.static, **kw)
            future = self._future_frame(dates)
            x_cols = [UID, DS, *self.future_exog, *self.lagged_exog.values(), *self.extra]
            pred = fcst.predict(
                h=len(dates),
                X_df=future[x_cols] if len(x_cols) > 2 else None,
                level=[80] if probabilistic else None,
            )
        pred = pred.rename(columns={model: "y_hat"})
        if probabilistic:
            pred = pred.rename(columns={f"{model}-lo-80": "y_lo", f"{model}-hi-80": "y_hi"})
        return pred.merge(future[[UID, DS, Y]], on=[UID, DS], how="left")

    def _statsforecast_models(self) -> list[Any]:
        from statsforecast.models import (
            ADIDA,
            IMAPA,
            AutoETS,
            CrostonOptimized,
            Naive,
            SeasonalNaive,
            WindowAverage,
        )

        models = [
            Naive(alias="naive"),
            SeasonalNaive(season_length=self.season, alias="seasonal_naive"),
            AutoETS(season_length=self.season, alias="auto_ets"),
            CrostonOptimized(alias="croston_optimized"),
            ADIDA(alias="adida"),
            IMAPA(alias="imapa"),
        ]
        cs = self.card.business.current_solution
        if cs and cs.rule and cs.rule.startswith("moving_average_"):
            window = int(cs.rule.rsplit("_", 1)[1])
            models.append(WindowAverage(window_size=window, alias="current_solution"))
        return models

    def _baseline_predict(
        self, name: str, cutoff: pd.Timestamp, dates: list[pd.Timestamp]
    ) -> pd.DataFrame:
        assert self.data is not None
        future = self._future_frame(dates)
        cs = self.card.business.current_solution
        if name == "current_solution" and cs and cs.predictions_col:
            col = self.data[[UID, DS, cs.predictions_col]].rename(
                columns={cs.predictions_col: "y_hat"}
            )
            return future[[UID, DS, Y]].merge(col, on=[UID, DS], how="left")
        if name == "current_solution" and cs and cs.rule in {"naive", "seasonal_naive"}:
            name = cs.rule
        key = (cutoff, dates[-1])
        if key not in self._baseline_cache:
            from statsforecast import StatsForecast

            train = self.data.loc[self.data[DS] <= cutoff, [UID, DS, Y]].dropna(subset=[Y])
            sf = StatsForecast(
                models=self._statsforecast_models(), freq=self.freq, n_jobs=self.n_jobs
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fc = sf.forecast(df=train, h=len(dates))
            self._baseline_cache[key] = fc.reset_index() if UID not in fc else fc
        fc = self._baseline_cache[key]
        pred = fc[[UID, DS, name]].rename(columns={name: "y_hat"})
        return future[[UID, DS, Y]].merge(pred, on=[UID, DS], how="left")

    def fit_final(self, spec: ModelSpec, params: dict[str, Any]) -> Any:
        """Reentrena con todos los datos (desarrollo + holdout) para el modelo final."""
        assert self._full is not None
        data = self._full.dropna(subset=[Y])
        if spec.kind != "ml":
            return {"model": spec.name, "kind": spec.kind}
        fcst = self.mlforecast(spec.name, params)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fcst.fit(data[[UID, DS, Y, *self.feature_columns]], static_features=self.static)
        return fcst

    # ------------------------------------------------------------------ métricas

    def _naive_scale(self, cutoff: pd.Timestamp) -> pd.Series:
        assert self.data is not None
        hist = self.data.loc[self.data[DS] <= cutoff, [UID, Y]].dropna()
        return hist.groupby(UID, observed=True)[Y].apply(lambda s: s.diff().abs().mean())

    def score(self, preds: Predictions, card: Card) -> dict[str, float]:
        m = card.metrics
        codes = [m.primary, *(m.secondary or [])]
        out: dict[str, float] = {}
        y, yh = preds[Y].to_numpy(), preds["y_hat"].to_numpy()
        for code in dict.fromkeys(codes):
            if code == "wape":
                out[code] = M.wape(y, yh)
            elif code == "bias":
                out[code] = M.bias(y, yh)
            elif code == "mae":
                out[code] = M.mae(y, yh)
            elif code == "rmse":
                out[code] = M.rmse(y, yh)
            elif code == "pinball":
                out[code] = M.pinball(y, yh, m.quantile or 0.5)
            elif code == "mase":
                scale = pd.concat(
                    [
                        preds.loc[preds["cutoff"] == c, [UID]]
                        .merge(self._naive_scale(c).rename("scale"), on=UID, how="left")["scale"]
                        .set_axis(preds.index[preds["cutoff"] == c])
                        for c in preds["cutoff"].unique()
                    ]
                ).reindex(preds.index)
                out[code] = M.mase(y, yh, scale.fillna(0).to_numpy())
            elif code in {"pinball_multi", "coverage"}:
                lo = preds["y_lo"].to_numpy() if "y_lo" in preds else yh
                hi = preds["y_hi"].to_numpy() if "y_hi" in preds else yh
                if code == "coverage":
                    out[code] = M.coverage(y, lo, hi)
                else:
                    out[code] = float(
                        np.mean(
                            [M.pinball(y, lo, 0.1), M.pinball(y, yh, 0.5), M.pinball(y, hi, 0.9)]
                        )
                    )
        return out

    def error_slices(self, preds: Predictions, card: Card) -> pd.DataFrame:
        """WAPE y sesgo por serie, segmento de demanda, nivel de volumen y estáticas."""
        assert self._full is not None
        df = preds.copy()
        if self.segments is None:
            self.segments = demand_segments(self._full)
        df = df.merge(self.segments.reset_index(), on=UID, how="left")
        volume = self._full.groupby(UID, observed=True)[Y].sum()
        levels = pd.qcut(volume.rank(method="first"), 4, labels=["Q1", "Q2", "Q3", "Q4"])
        df = df.merge(levels.rename("volume_level").reset_index(), on=UID, how="left")
        statics = self._full.groupby(UID, observed=True)[self.static].first()
        for c in self.static:
            if c in self.labels:
                names = dict(enumerate(self.labels[c]))
                statics[c] = statics[c].map(lambda v, n=names: n.get(v, "(nulo)"))
        statics = statics.reset_index()
        df = df.merge(statics, on=UID, how="left")

        rows = []
        for dim in [UID, "segment", "volume_level", *self.static]:
            for value, g in df.groupby(dim, observed=True):
                rows.append(
                    {
                        "slice": "series" if dim == UID else dim,
                        "value": str(value),
                        "n": len(g),
                        "actual": float(g[Y].sum()),
                        "wape": M.wape(g[Y], g["y_hat"]),
                        "bias": M.bias(g[Y], g["y_hat"]),
                    }
                )
        return pd.DataFrame(rows)


class _FlamlRegressor:
    """Envoltorio sklearn de FLAML AutoML para usarlo como modelo de mlforecast (retador)."""

    def __init__(self, automl_cls: Any, seconds: float, seed: int):
        self.automl_cls, self.seconds, self.seed = automl_cls, seconds, seed

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {"automl_cls": self.automl_cls, "seconds": self.seconds, "seed": self.seed}

    def set_params(self, **params: Any) -> _FlamlRegressor:
        for k, v in params.items():
            setattr(self, k, v)
        return self

    def fit(self, X: Any, y: Any) -> _FlamlRegressor:
        self.model_ = self.automl_cls()
        self.model_.fit(
            X,
            y,
            task="regression",
            time_budget=self.seconds,
            seed=self.seed,
            verbose=0,
            estimator_list=["lgbm", "xgboost", "rf", "extra_tree"],
        )
        return self

    def predict(self, X: Any) -> Any:
        return self.model_.predict(X)


def autogluon_predict(
    adapter: ForecastingAdapter, split: Split, seconds: float, workdir: str
) -> pd.DataFrame:
    """Retador AutoGluon TimeSeries sobre el mismo split (extra `autogluon`)."""
    from autogluon.timeseries import TimeSeriesDataFrame, TimeSeriesPredictor

    assert adapter.data is not None
    known = [*adapter.future_exog, *adapter.lagged_exog.values(), *adapter.extra]
    statics = None
    if adapter.static:
        statics = adapter.data.groupby(UID, observed=True)[adapter.static].first().reset_index()
    parts = []
    origins = adapter._origins(split)
    for i, (cutoff, dates) in enumerate(origins):
        train = adapter.data[adapter.data[DS] <= cutoff].dropna(subset=[Y])
        tsdf = TimeSeriesDataFrame.from_data_frame(
            train[[UID, DS, Y, *known]],
            id_column=UID,
            timestamp_column=DS,
            static_features_df=statics,
        )
        predictor = TimeSeriesPredictor(
            prediction_length=len(dates),
            target=Y,
            known_covariates_names=known or None,
            freq=adapter.freq,
            eval_metric="WAPE",
            path=f"{workdir}/ag_{split.fold}_{i}",
            verbosity=0,
        )
        predictor.fit(
            tsdf, time_limit=max(int(seconds / len(origins)), 30), random_seed=adapter.seed
        )
        future = adapter._future_frame(dates)
        cov = None
        if known:
            cov = TimeSeriesDataFrame.from_data_frame(
                future[[UID, DS, *known]], id_column=UID, timestamp_column=DS
            )
        pred = predictor.predict(tsdf, known_covariates=cov).reset_index()
        pred = pred.rename(columns={"item_id": UID, "timestamp": DS, "mean": "y_hat"})
        pred = future[[UID, DS, Y]].merge(pred[[UID, DS, "y_hat"]], on=[UID, DS], how="left")
        pred["cutoff"] = cutoff
        parts.append(pred)
    out = pd.concat(parts, ignore_index=True)
    out["fold"] = split.fold
    if adapter.nonnegative:
        out["y_hat"] = out["y_hat"].clip(lower=0)
    return out.dropna(subset=[Y]).reset_index(drop=True)
