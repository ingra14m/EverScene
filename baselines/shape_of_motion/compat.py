"""Runtime-only dependency fallbacks for the released Shape-of-Motion code.

The upstream initializer imports CuPy and cuML at module import time. cuML is a
large optional dependency for this benchmark: only KMeans and HDBSCAN are used,
and the default path uses KMeans. This module installs API-compatible sklearn
wrappers when cuML is unavailable. Real CuPy remains preferred for track
interpolation; a NumPy-backed module shim is the final CPU fallback.
"""

from __future__ import annotations

import importlib
import sys
import types
from typing import Any

import numpy as np


def _to_numpy(value: Any) -> np.ndarray:
    """Move torch/CuPy-like inputs to a NumPy array without implicit copies."""
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
    except ImportError:
        pass
    if hasattr(value, "get"):
        return np.asarray(value.get())
    module = sys.modules.get("cupy")
    if module is not None and hasattr(module, "asnumpy"):
        try:
            return np.asarray(module.asnumpy(value))
        except (TypeError, ValueError):
            pass
    return np.asarray(value)


class SklearnKMeans:
    """Minimal cuML KMeans surface backed by sklearn.cluster.KMeans."""

    def __init__(self, n_clusters: int = 8, **kwargs):
        from sklearn.cluster import KMeans

        supported = {
            "init", "n_init", "max_iter", "tol", "verbose", "random_state",
            "copy_x", "algorithm",
        }
        options = {key: value for key, value in kwargs.items() if key in supported}
        options.setdefault("n_init", "auto")
        self._model = KMeans(n_clusters=n_clusters, **options)
        self.labels_: np.ndarray | None = None

    def fit(self, values):
        self._model.fit(_to_numpy(values))
        self.labels_ = np.asarray(self._model.labels_)
        return self


class SklearnHDBSCAN:
    """Minimal cuML HDBSCAN surface backed by sklearn.cluster.HDBSCAN."""

    def __init__(self, **kwargs):
        try:
            from sklearn.cluster import HDBSCAN
        except ImportError as error:
            raise RuntimeError(
                "HDBSCAN fallback requires scikit-learn >= 1.3; the default "
                "Shape-of-Motion initializer uses KMeans"
            ) from error
        supported = {
            "min_cluster_size", "min_samples", "cluster_selection_epsilon",
            "max_cluster_size", "metric", "metric_params", "alpha", "algorithm",
            "leaf_size", "n_jobs", "cluster_selection_method", "allow_single_cluster",
            "store_centers", "copy",
        }
        options = {key: value for key, value in kwargs.items() if key in supported}
        self._model = HDBSCAN(**options)
        self.labels_: np.ndarray | None = None

    def fit(self, values):
        self._model.fit(_to_numpy(values))
        self.labels_ = np.asarray(self._model.labels_)
        return self


def _numpy_cupy_module(reason: str) -> types.ModuleType:
    module = types.ModuleType("cupy")
    module.__dict__["__shape_of_motion_fallback__"] = True
    module.__dict__["__shape_of_motion_reason__"] = reason
    module.ndarray = np.ndarray
    module.linalg = np.linalg

    def asarray(value, dtype=None):
        return np.asarray(_to_numpy(value), dtype=dtype)

    module.asarray = asarray
    module.asnumpy = np.asarray
    for name in (
        "arange", "argmax", "concatenate", "flip", "interp", "tile", "where",
        "zeros", "zeros_like",
    ):
        setattr(module, name, getattr(np, name))

    def module_getattr(name: str):
        return getattr(np, name)

    module.__getattr__ = module_getattr
    return module


def _sklearn_cuml_module(reason: str) -> types.ModuleType:
    module = types.ModuleType("cuml")
    module.__dict__["__shape_of_motion_fallback__"] = True
    module.__dict__["__shape_of_motion_reason__"] = reason
    module.KMeans = SklearnKMeans
    module.HDBSCAN = SklearnHDBSCAN
    return module


def install_shape_of_motion_compat(*, force_sklearn: bool = False,
                                   force_numpy_cupy: bool = False) -> dict:
    """Install import shims before importing ``flow3d.init_utils``.

    Returns a serializable backend report for logs and experiment metadata.
    """
    report = {"cupy_backend": None, "cluster_backend": None, "warnings": []}

    if force_numpy_cupy:
        reason = "forced NumPy CuPy fallback"
        sys.modules["cupy"] = _numpy_cupy_module(reason)
        report["cupy_backend"] = "numpy"
        report["warnings"].append(
            "CuPy operations run on CPU; Shape-of-Motion initialization will be slower")
    else:
        try:
            cupy = importlib.import_module("cupy")
            probe = cupy.asarray(np.asarray([0.0], dtype=np.float32))
            cupy.asnumpy(probe)
            report["cupy_backend"] = "cupy"
        except Exception as error:  # CUDA runtime/ABI failures are not ImportError.
            reason = f"CuPy unavailable: {type(error).__name__}: {error}"
            sys.modules.pop("cupy", None)
            sys.modules["cupy"] = _numpy_cupy_module(reason)
            report["cupy_backend"] = "numpy"
            report["warnings"].extend([
                reason,
                "CuPy operations run on CPU; Shape-of-Motion initialization will be slower",
            ])

    if not force_sklearn:
        try:
            cuml = importlib.import_module("cuml")
            if not hasattr(cuml, "KMeans") or not hasattr(cuml, "HDBSCAN"):
                raise AttributeError("cuml does not expose KMeans and HDBSCAN")
            report["cluster_backend"] = "cuml"
        except Exception as error:
            reason = f"cuML unavailable: {type(error).__name__}: {error}"
            sys.modules.pop("cuml", None)
            sys.modules["cuml"] = _sklearn_cuml_module(reason)
            report["cluster_backend"] = "sklearn"
            report["warnings"].append(reason)
    else:
        reason = "forced sklearn clustering fallback"
        sys.modules["cuml"] = _sklearn_cuml_module(reason)
        report["cluster_backend"] = "sklearn"

    return report
