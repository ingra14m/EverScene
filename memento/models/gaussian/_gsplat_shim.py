"""Nodes without a CUDA toolkit can load a prebuilt gsplat_cuda extension from
$TORCH_EXTENSIONS_DIR.

gsplat's import-time backend (`gsplat/cuda/_backend.py`) gates on `cuda_toolkit_available()`
(i.e. whether `nvcc` runs). Without a toolkit it prints "No CUDA toolkit found. gsplat will be
disabled." and sets `_C = None`, without checking for a prebuilt `gsplat_cuda.so` under
`$TORCH_EXTENSIONS_DIR/gsplat_cuda/`; any later `rasterization(...)` call then fails.

This shim loads that prebuilt `.so` directly via torch's `_import_module_from_library`
(no ninja, nvcc or recompile) and assigns it to gsplat's module-global `_C`, which the lazy
CUDA wrappers read at call time. It is a no-op when gsplat has already loaded its backend
(`_C` is not None), e.g. on a machine with a CUDA toolkit.
"""

import os


def ensure_gsplat_loaded() -> bool:
    """Return True if gsplat's CUDA backend is usable (already, or after loading the
    prebuilt .so). Best-effort: never raises."""
    try:
        import gsplat.cuda._backend as bk
    except Exception:
        return False
    if getattr(bk, "_C", None) is not None:
        return True
    ext_dir = os.environ.get("TORCH_EXTENSIONS_DIR")
    if not ext_dir:
        return False
    build_dir = os.path.join(ext_dir, "gsplat_cuda")
    if not os.path.exists(os.path.join(build_dir, "gsplat_cuda.so")):
        return False
    try:
        from torch.utils.cpp_extension import _import_module_from_library

        bk._C = _import_module_from_library("gsplat_cuda", build_dir, True)
        return True
    except Exception as e:  # noqa: BLE001
        print(f"[gsplat_shim] failed to load prebuilt gsplat: {e}", flush=True)
        return False
