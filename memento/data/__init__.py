from .datasets.adt import ADTDataset, ADTSequence
from .datasets.aria4dgt import (
    Aria4DGTDataset,
    Aria4DGTSequence,
    jitter_input_exposure,
    make_exposure_jitter_rng,
)
from .combined import WeightedInterleave
from .datasets.dl3dv import DL3DV4DDataset, DL3DVDataset, build_dl3dv_index
from .datasets.re10k_acid import Re10kAcidDataset

__all__ = [
    "DL3DVDataset",
    "DL3DV4DDataset",
    "Re10kAcidDataset",
    "ADTDataset",
    "ADTSequence",
    "Aria4DGTDataset",
    "Aria4DGTSequence",
    "jitter_input_exposure",
    "make_exposure_jitter_rng",
    "WeightedInterleave",
    "build_dl3dv_index",
    "build_dataset",
    "build_4d_dataset",
    "configured_4d_image_shapes",
]


def _spec_image_shape(spec, cfg) -> tuple[int, int]:
    shape = tuple(spec.get("image_shape", cfg.image_shape))
    if len(shape) != 2 or any(int(v) <= 0 for v in shape):
        raise ValueError(f"dataset {spec.get('name')!r} has invalid image_shape={shape}")
    return int(shape[0]), int(shape[1])


def configured_4d_image_shapes(cfg) -> tuple[tuple[int, int], ...]:
    """Effective per-spec image shapes, in stable first-seen order."""
    specs = cfg.datasets or [{}]
    return tuple(dict.fromkeys(_spec_image_shape(spec, cfg) for spec in specs))


def build_dataset(cfg):
    """Build the (possibly interleaved) training dataset from a DataConfig."""
    parts, weights = [], []
    for spec in cfg.datasets:
        name = spec["name"]
        common = dict(
            image_shape=_spec_image_shape(spec, cfg),
            num_context=cfg.num_context,
            min_stride=cfg.min_stride,
            max_stride=spec.get("max_stride", cfg.max_stride),
            seed=cfg.seed,
        )
        if name == "dl3dv":
            ds = DL3DVDataset(root=spec["root"], index_file=spec.get("index_file"),
                              subsets=spec.get("subsets"), **common)
        elif name in ("re10k", "acid"):
            ds = Re10kAcidDataset(root=spec["root"], stage=spec.get("stage", "train"),
                                  name=name, **common)
        else:
            raise ValueError(f"Unknown dataset name: {name}")
        parts.append(ds)
        weights.append(spec.get("weight", 1.0))
    if len(parts) == 1:
        return parts[0]
    return WeightedInterleave(parts, weights, seed=cfg.seed)


def build_4d_dataset(cfg):
    """Build the (possibly interleaved) dynamic-4D dataset (GT-pose mode) from a DataConfig."""
    parts, weights = [], []
    for spec in cfg.datasets:
        name = spec["name"]
        common = dict(
            image_shape=_spec_image_shape(spec, cfg),
            num_input=cfg.num_input,
            num_target=cfg.num_target,
            fps=spec.get("fps", cfg.fps),
            seed=cfg.seed,
        )
        if name == "adt":
            ds = ADTDataset(root=spec["root"], samples_per_seq=spec.get("samples_per_seq", 64), **common)
        elif name == "dl3dv4d":
            ds = DL3DV4DDataset(root=spec["root"], index_file=spec.get("index_file"),
                                subsets=spec.get("subsets"), **common)
        elif name == "aria4dgt":
            # Frame-rate randomization (fps_set) and revisit targets (future) — aria4dgt only;
            # None/[] disables them.
            future = None
            if getattr(cfg, "future_frac", 0.0) > 0:
                future = dict(frac=cfg.future_frac, min_s=cfg.future_min_s,
                              max_s=cfg.future_max_s, prox=cfg.future_prox,
                              dir_deg=cfg.future_dir_deg)
            ds = Aria4DGTDataset(root=spec["root"], seq_list=spec.get("seq_list"),
                                 samples_per_seq=spec.get("samples_per_seq", 64),
                                 cache_root=spec.get("cache_root", "/tmp/aria4dgt_frames"),
                                 target_mode=getattr(cfg, "target_mode", "disjoint"),
                                 load_depth=spec.get("load_depth", getattr(cfg, "load_depth", False)),
                                 load_flow=spec.get("load_flow", getattr(cfg, "load_flow", False)),
                                 fps_set=list(getattr(cfg, "fps_set", []) or []),
                                 future=future,
                                 sequence_allowlist=spec.get("sequence_allowlist"),
                                 sequence_subdir=spec.get("sequence_subdir"),
                                 loaded_to_seconds=spec.get("loaded_to_seconds", 1e9),
                                 relative_time=spec.get("relative_time", True),
                                 mono_targets=spec.get(
                                     "mono_targets", getattr(cfg, "mono_targets", False)),
                                 mono_shape=tuple(spec.get(
                                     "mono_shape", getattr(cfg, "mono_shape", (256, 256)))),
                                 mono_per_stream=spec.get(
                                     "mono_per_stream", getattr(cfg, "mono_per_stream", 1)),
                                 exp_jitter=spec.get(
                                     "exp_jitter", getattr(cfg, "exp_jitter", False)),
                                 exp_jitter_gain=spec.get(
                                     "exp_jitter_gain", getattr(cfg, "exp_jitter_gain", 0.25)),
                                 exp_jitter_bias=spec.get(
                                     "exp_jitter_bias", getattr(cfg, "exp_jitter_bias", 0.05)),
                                 exp_jitter_gamma=spec.get(
                                     "exp_jitter_gamma", getattr(cfg, "exp_jitter_gamma", 0.15)),
                                 **common)
        else:
            raise ValueError(f"Unknown 4D dataset name: {name}")
        parts.append(ds)
        weights.append(spec.get("weight", 1.0))
    if len(parts) == 1:
        return parts[0]
    return WeightedInterleave(parts, weights, seed=cfg.seed)
