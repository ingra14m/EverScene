"""Decode-contract metadata shared by training and evaluation tools."""

from __future__ import annotations

from collections.abc import Mapping


CONTRACT_VERSION = 1
LEGACY_CONTRACT = {
    "version": 0,
    "renderer": "3dgs",
    "anchor_scale_source": "teacher",
}


# Decode options a checkpoint was TRAINED with. Recording them turns "evaluated with the
# wrong flags" (e.g. a forgotten --align_cameras) from a silent mis-read into an error.
# Optional and additive: a checkpoint that omits a key is simply not checked on it, so
# checkpoints without this metadata still load.
DECODE_KEYS = (
    "align_cameras", "gs_velocity_max", "gs_ms3_downmax_mult", "gs_omega_downmax_mult",
    "gs_ms3_clamp", "gs_omega_clamp", "gs_scale_footprint", "gs_footprint_mult_min",
    "gs_footprint_mult_max", "gs_footprint_cap", "gs_scale_min", "gs_scale_max",
    "gs_duration_max", "gs_duration_log", "gs_duration_floor",
    "ms3_deg", "omega_deg", "magic_num", "magic_patch", "magic_coverage",
    # Residual colour: colour decoded as source pixel + residual rather than an absolute
    # sigmoid. Scoring a residual-colour checkpoint without --pixel_color would decode a
    # zero-centred residual as an absolute colour.
    "gs_pixel_color",
    # Encoder options (bounded scene memory): not decode options in the Gaussian sense, but
    # an eval that rebuilds the encoder without the memory (or with a different
    # ring/grid/novelty, gate init or K/V alignment adapters) silently mis-reads the
    # checkpoint in the same way.
    "scene_mem_tokens", "scene_mem_grid", "scene_mem_novelty",
    "scene_mem_gate_init", "scene_mem_adapter",
)


def make_checkpoint_contract(renderer: str, anchor_scale_source: str,
                             decode: Mapping | None = None) -> dict[str, object]:
    if renderer not in ("3dgs", "2dgs"):
        raise ValueError(f"unsupported renderer contract {renderer!r}")
    if anchor_scale_source not in ("teacher", "student"):
        raise ValueError(f"unsupported anchor-scale contract {anchor_scale_source!r}")
    out: dict[str, object] = {
        "version": CONTRACT_VERSION,
        "renderer": renderer,
        "anchor_scale_source": anchor_scale_source,
    }
    if decode:
        out["decode"] = {k: decode[k] for k in DECODE_KEYS if k in decode}
    return out


def resolve_scene_mem(checkpoint: Mapping, model_state: Mapping,
                      tokens: int = -1, grid: int = -1, novelty: float = -1.0,
                      label: str = "checkpoint") -> tuple[int, int, float, bool]:
    """Resolve the scene-memory encoder config for evaluating a checkpoint.

    The state dict says whether the gate parameter (and the K/V alignment adapters)
    exist; the contract carries the ring/grid/novelty it was trained with. Negative
    args (the flag defaults) mean "take the checkpoint's own values"; a non-negative
    arg is an explicit override that the caller must also pass through
    ``validate_checkpoint_contract(decode=...)`` so a wrong value raises instead of
    silently rebuilding a different encoder. Returns ``(tokens, grid, novelty,
    adapter)``; adapter presence is read from the state dict, which is authoritative."""
    has_gate = any(k.startswith("aggregator.scene_mem_gate") for k in model_state)
    has_adapter = any(k.startswith("aggregator.scene_mem_adapt") for k in model_state)
    contract, _ = read_checkpoint_contract(checkpoint)
    dec = contract.get("decode") or {}
    r_tokens = int(tokens if tokens >= 0 else dec.get("scene_mem_tokens", 0))
    r_grid = int(grid if grid >= 0 else dec.get("scene_mem_grid", 4))
    r_novelty = float(novelty if novelty >= 0 else dec.get("scene_mem_novelty", 0.0))
    if has_gate and r_tokens <= 0:
        raise ValueError(
            f"{label} carries aggregator.scene_mem_gate but neither its contract nor "
            "the flags say how the memory was configured; pass --scene_mem_tokens/"
            "--scene_mem_grid/--scene_mem_novelty matching training")
    if not has_gate and r_tokens > 0:
        raise ValueError(
            f"{label} has no scene_mem_gate but scene_mem_tokens={r_tokens} was "
            "requested — the checkpoint was not trained with the scene memory")
    if has_adapter and not has_gate:
        raise ValueError(f"{label} carries scene_mem adapters without the gate — "
                         "corrupt or hand-edited checkpoint")
    return r_tokens, r_grid, r_novelty, has_adapter


def read_checkpoint_contract(checkpoint: Mapping) -> tuple[dict[str, object], bool]:
    """Return ``(contract, is_legacy)``; metadata-free checkpoints use legacy defaults."""
    raw = checkpoint.get("contract")
    if raw is None:
        return dict(LEGACY_CONTRACT), True
    if not isinstance(raw, Mapping):
        raise ValueError(f"checkpoint contract must be a mapping, got {type(raw).__name__}")
    version = int(raw.get("version", -1))
    if version != CONTRACT_VERSION:
        raise ValueError(f"unsupported checkpoint contract version {version}")
    contract = make_checkpoint_contract(
        str(raw.get("renderer", "")),
        str(raw.get("anchor_scale_source", "")),
        raw.get("decode"),
    )
    return contract, False


def validate_checkpoint_contract(
    checkpoint: Mapping,
    *,
    renderer: str,
    anchor_scale_source: str,
    allow_legacy_override: bool = False,
    decode: Mapping | None = None,
    label: str = "checkpoint",
) -> dict[str, object]:
    """Fail loudly when runtime decode choices disagree with checkpoint metadata.

    ``allow_legacy_override`` exists only for plumbing a metadata-free legacy checkpoint
    through a new renderer. It never bypasses metadata on newly trained checkpoints.
    """
    expected = make_checkpoint_contract(renderer, anchor_scale_source)
    actual, legacy = read_checkpoint_contract(checkpoint)
    mismatches = [
        key for key in ("renderer", "anchor_scale_source")
        if actual[key] != expected[key]
    ]
    if mismatches and not (legacy and allow_legacy_override):
        detail = ", ".join(
            f"{key}: ckpt={actual[key]!r} runtime={expected[key]!r}" for key in mismatches
        )
        legacy_hint = (
            " Use --allow_legacy_contract_override only for an intentional plumbing "
            "probe of a metadata-free legacy checkpoint."
            if legacy else ""
        )
        raise ValueError(f"{label} decode-contract mismatch ({detail}).{legacy_hint}")

    # Decode options: compare only the keys the checkpoint actually carries, so a
    # checkpoint without decode metadata is unaffected.
    ck_dec = actual.get("decode") or {}
    if ck_dec and decode is not None:
        def _same(a, b):
            if isinstance(a, bool) or isinstance(b, bool):
                return bool(a) == bool(b)
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                return abs(float(a) - float(b)) <= 1e-9 * max(1.0, abs(float(a)))
            return a == b
        bad = [f"{k}: ckpt={ck_dec[k]!r} runtime={decode[k]!r}"
               for k in ck_dec if k in decode and not _same(ck_dec[k], decode[k])]
        if bad:
            raise ValueError(
                f"{label} decode-option mismatch ({'; '.join(bad)}). The checkpoint was "
                "TRAINED with these values; decoding it with others silently mis-reads "
                "every Gaussian. Pass the matching eval flags.")
    return actual
