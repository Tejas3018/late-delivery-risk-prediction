"""Loads the versioned model bundle exported by notebooks/01_training.ipynb.

The bundle carries its own feature-engineering module (ldr_features.py); the fitted preprocessor
references it, so it is imported from the bundle directory *before* unpickling. This guarantees the
API serves exactly the preprocessing used in training.
"""
from __future__ import annotations

import importlib.util
import json
import logging
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb

log = logging.getLogger(__name__)

REQUIRED_FILES = ("metadata.json", "ldr_features.py", "preprocessor.joblib", "classifier.json", "regressor.json")


class BundleError(RuntimeError):
    pass


class ModelBundle:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        missing = [f for f in REQUIRED_FILES if not (self.directory / f).exists()]
        if missing:
            raise BundleError(f"model bundle at {self.directory} is missing: {missing}")

        self.metadata: dict[str, Any] = self._read_json("metadata.json")
        self.features: ModuleType = self._import_features_module()
        self.preprocessor = joblib.load(self.directory / "preprocessor.joblib")
        self.classifier = xgb.Booster()
        self.classifier.load_model(self.directory / "classifier.json")
        self.regressor = xgb.Booster()
        self.regressor.load_model(self.directory / "regressor.json")

        self.feature_names: list[str] = self.metadata["model_feature_names"]
        self.feature_groups = np.asarray(self.metadata["feature_groups"])
        self.group_labels: dict[str, str] = self.metadata["group_labels"]
        self.overview: dict[str, Any] = self._read_json("overview.json", default={})
        self.samples: list[dict[str, Any]] = self._read_json("sample_orders.json", default=[])
        self.warnings = self._version_warnings()
        for w in self.warnings:
            log.warning(w)

    # ------------------------------------------------------------------ loading helpers
    def _read_json(self, name: str, default: Any = None) -> Any:
        path = self.directory / name
        if not path.exists():
            if default is not None:
                return default
            raise BundleError(f"missing {name}")
        return json.loads(path.read_text(encoding="utf-8"))

    def _import_features_module(self) -> ModuleType:
        path = self.directory / "ldr_features.py"
        spec = importlib.util.spec_from_file_location("ldr_features", path)
        if spec is None or spec.loader is None:
            raise BundleError(f"cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules["ldr_features"] = module  # the pickled preprocessor references this name
        spec.loader.exec_module(module)
        return module

    def _version_warnings(self) -> list[str]:
        trained = self.metadata.get("library_versions", {})
        installed = {"scikit-learn": sklearn.__version__, "xgboost": xgb.__version__}
        return [f"{lib} version mismatch: bundle trained with {trained[lib]}, installed {ver}"
                for lib, ver in installed.items() if lib in trained and trained[lib] != ver]

    # ------------------------------------------------------------------ properties
    @property
    def version(self) -> str:
        return self.metadata["bundle_version"]

    @property
    def input_columns(self) -> list[str]:
        return self.metadata["input_columns"]

    @property
    def input_schema(self) -> dict[str, Any]:
        return self.metadata["input_schema"]

    @property
    def operating_threshold(self) -> float:
        return float(self.metadata["thresholds"]["operating"])

    @property
    def risk_tiers(self) -> dict[str, float]:
        return self.metadata["risk_tiers"]

    # ------------------------------------------------------------------ inference
    def to_input_frame(self, orders: list[dict[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame(orders)
        sched = df["shipping_mode"].map(self.metadata["scheduled_days_by_mode"]).astype(float)
        if "days_for_shipment_scheduled" not in df:
            df["days_for_shipment_scheduled"] = sched
        else:
            df["days_for_shipment_scheduled"] = pd.to_numeric(
                df["days_for_shipment_scheduled"], errors="coerce").fillna(sched)
        df["order_date"] = pd.to_datetime(df["order_date"], utc=False)
        return df[self.input_columns]

    def _dmatrix(self, X: pd.DataFrame) -> xgb.DMatrix:
        mat = pd.DataFrame(self.preprocessor.transform(X), columns=self.feature_names).astype(np.float32)
        return xgb.DMatrix(mat)

    def predict(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Returns (p_late [n], delay quantiles [n, 2] = p50, p90)."""
        dm = self._dmatrix(X)
        p = self.classifier.predict(dm)
        q = self.regressor.predict(dm).reshape(-1, 2)
        q[:, 1] = np.maximum(q[:, 1], q[:, 0])
        return p, q

    def contributions(self, X: pd.DataFrame) -> np.ndarray:
        """TreeSHAP contributions in log-odds, shape [n, n_features + 1] (last column = bias)."""
        return self.classifier.predict(self._dmatrix(X), pred_contribs=True)
