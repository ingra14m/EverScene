"""Training config schema (YAML -> dataclasses) for the static and dynamic-4D trainers.

Defaults reproduce the plain path; every optional mechanism is off unless enabled. Units:
world units are the anchor-scale unit when ``anchor_scale`` is on, times are in seconds,
and step windows are optimizer steps.
"""

from dataclasses import dataclass, field


@dataclass
class DataConfig:
    """Datasets and per-sample view sampling. Options marked "aria4dgt only" are read only by
    the aria4dgt loader, and most of them can be overridden per entry in ``datasets``."""

    # Dataset mixture: list of dicts {name, root, weight, ...}; per-entry keys (image_shape,
    # fps, load_depth, ...) override the matching fields below.
    datasets: list = field(default_factory=list)
    image_shape: tuple[int, int] = (224, 448)   # (H, W) training/render resolution in pixels
    # Static trainer (train.py): number of context views and the random frame-stride range
    # between consecutive context views.
    num_context: int = 4
    min_stride: int = 1
    max_stride: int = 12
    seed: int = 0                               # data-sampling seed
    # Dynamic-4D trainer (GT poses): INPUT frames fed to the encoder, TARGET frames rendered
    # and supervised, and the frame rate (Hz) at which the window is sampled.
    num_input: int = 16
    num_target: int = 16
    fps: float = 10.0
    # Target sampling (aria4dgt): "disjoint" = num_target held-out novel-time frames excluded
    # from the inputs; "superset" = 4DGT-style, the targets are the full num_target-frame
    # window and the inputs a num_input subset of it (reconstruction + interpolation).
    target_mode: str = "disjoint"
    # Decode the dataset depth priors and emit per-target "depth" + "depth_valid" for
    # loss.w_depth_gt. aria4dgt only.
    load_depth: bool = False
    # Decode the optical-flow priors and emit per-INPUT-frame "flow_residual" (ego-motion-
    # compensated residual flow, px/s at the training resolution, computed in the loader from
    # the metric poses and depth prior) + "flow_valid", for loss.covt_flow_gate. Implies
    # load_depth. aria4dgt only.
    load_flow: bool = False
    # Emit the monochrome SLAM camera streams as extra supervision target views (own
    # poses/intrinsics, timestamps on the RGB time axis) for loss.w_mono; inputs stay RGB.
    # mono_shape is their (H, W); mono_per_stream the frames per SLAM stream per window.
    # aria4dgt only.
    mono_targets: bool = False
    mono_shape: tuple[int, int] = (256, 256)
    mono_per_stream: int = 1
    # Independent per-input-frame exposure augmentation; targets stay clean (including
    # input-time targets in "superset" mode). Amplitudes are symmetric around identity:
    # gain/gamma factors in [1-a, 1+a], bias in [-a, a]. aria4dgt only.
    exp_jitter: bool = False
    exp_jitter_gain: float = 0.25
    exp_jitter_bias: float = 0.05
    exp_jitter_gamma: float = 0.15
    # Frame-rate randomization: per-sample fps drawn uniformly from this list (repeat an entry
    # to weight it, e.g. [15, 15, 7.5, 5] = 50/25/25%). A lower fps stretches the same
    # num_target-frame window over more time, extending the persistence horizon the render
    # loss sees. Must contain `fps`; [] = always `fps`. aria4dgt only.
    fps_set: list = field(default_factory=list)
    # Revisit/future targets (aria4dgt, target_mode="superset", causal=True): replace up to
    # future_frac of the novel targets with frames AFTER the window whose camera revisits an
    # input viewpoint (position within future_prox world units and viewing direction within
    # future_dir_deg degrees of the same input). The horizon is log-uniform in
    # [future_min_s, future_max_s] seconds, which keeps the temporal-opacity gradient alive at
    # every sigma_t scale. These targets are rendered from the full causal set, excluded from
    # LPIPS (unpredictable movers are an irreducible L1/SSIM floor; LPIPS would push blur),
    # and logged as psnr_future. 0 = off.
    future_frac: float = 0.0
    future_min_s: float = 2.0
    future_max_s: float = 30.0
    future_prox: float = 2.0
    future_dir_deg: float = 75.0


@dataclass
class OptimConfig:
    """AdamW + linear-warmup / cosine-decay schedule (floor = lr * min_lr_ratio)."""

    lr: float = 2e-4
    weight_decay: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.95
    warmup_steps: int = 1000
    max_steps: int = 30000
    grad_clip: float = 0.5                      # global grad-norm clip
    min_lr_ratio: float = 0.1
    # With train_backbone, the aggregator trains at lr * backbone_lr_mult and the heads at lr
    # (AnySplat-style), so the pretrained geometry prior is not forgotten.
    backbone_lr_mult: float = 0.1


@dataclass
class LossConfig:
    """Loss weights and schedules. A weight of 0 disables its term."""

    w_mse: float = 1.0                          # photometric MSE (set 0 when using w_l1)
    w_lpips: float = 0.05                       # perceptual LPIPS (network = lpips_net)
    # Additional AlexNet LPIPS term on the same view subset and ramp as w_lpips, evaluated at
    # render scale lpips_alex_scale (in [0.1, 1]).
    w_lpips_alex: float = 0.0
    lpips_alex_scale: float = 1.0
    # Bidirectional self-distillation: pull the causal render toward the same weights' render
    # without the causal mask (same views, prefix visibility and emission mask). Costs one
    # extra no-grad backbone forward per step.
    w_bidir_distill: float = 0.0
    # Luminance L1 + SSIM on the monochrome SLAM target views (needs data.mono_targets).
    w_mono: float = 0.0
    # Static trainer: L1 between rendered depth and the predicted depth on pixels whose depth
    # confidence lies above the conf_percentile quantile.
    w_depth: float = 0.1
    lpips_net: str = "vgg"                      # LPIPS backbone network (e.g. "vgg", "alex")
    conf_percentile: float = 0.3
    # Photometric terms for the 4D path: w_l1 * L1 + w_ssim * (1 - SSIM) [+ w_lpips * LPIPS].
    w_l1: float = 0.0
    w_ssim: float = 0.0
    # Gaussian-parameter regularizers (4DGT-style).
    w_occ: float = 0.0      # opacity entropy -> binary occupancy
    w_scale: float = 0.0    # compact splats
    w_ms3: float = 0.0      # penalize motion speed
    w_omega: float = 0.0    # penalize angular speed
    w_covt: float = 0.0     # temporal-extent regularizer (direction set by covt_prefer_long)
    # 2DGS surface regularizers (distortion, normal consistency); renderer="2dgs" only. They
    # switch from 0 to their configured values at step reg_ramp_start (no linear ramp).
    w_distort: float = 0.0
    w_normal: float = 0.0
    reg_ramp_start: int = 0
    # Direction of the cov_t regularizer. False = penalize long lifespans (short, prunable
    # Gaussians). True = 4DGT-style: penalize short lifespans (1/sqrt(cov_t)) so Gaussians
    # persist across the window, bounded by gs_duration_max; avoids empty novel-time renders.
    covt_prefer_long: bool = False
    # Motion gate for covt_prefer_long (world units/s; 0 = ungated). Only Gaussians whose
    # degree-0 speed is below this are pushed to persist; fast ones keep photometrically
    # chosen lifespans, since blanket long-lifespan pressure smears moving content.
    covt_motion_thresh: float = 0.0
    # Scale veto for the motion gate (world units; 0 = off): Gaussians whose max scale exceeds
    # this are excluded from the persistence push. Content whose motion the model fails to fit
    # reads speed ~0 and tends to saturate the scale cap; without the veto it would be pushed
    # long-lived and smear further. A typical value is 0.8 * gs_scale_max.
    covt_scale_veto: float = 0.0
    # Max rendered views per step that LPIPS runs on (evenly spaced over reconstruction and
    # novel times); L1/SSIM still cover all views. 0 = all views. Bounds LPIPS memory when
    # there are many targets.
    lpips_max_views: int = 0
    # Evaluate the LPIPS views in gradient-checkpointed chunks of this size (0 = one shot), so
    # peak perceptual activation memory scales with the chunk instead of lpips_max_views.
    lpips_chunk: int = 0
    # AnySplat-style depth distillation: log-depth MSE pulling the trainable student depth
    # toward the frozen teacher depth on high-confidence pixels. Decayed to 0 over
    # [distill_decay_start, distill_decay_end]; a constant weight would tie the student to
    # the lower-resolution teacher.
    w_depth_distill: float = 0.0
    # Distillation decay window (steps): effective weight = w_depth_distill * (1 - ramp).
    # A trainable backbone usually needs a later window (release after it has adapted).
    distill_decay_start: int = 5000
    distill_decay_end: int = 15000
    # Scale-and-shift-invariant MSE of the rendered target depth against the dataset depth
    # priors (needs data.load_depth). Constant, never decayed, so it supervises geometry at
    # all target times for the whole run.
    w_depth_gt: float = 0.0
    # SSIM term of the depth-prior loss on the same aligned and normalized depth maps.
    w_depth_gt_ssim: float = 0.0
    # Warm-in windows (steps) for the LPIPS weights and w_occ: weight * ramp(start, end). The
    # defaults suit a fresh head; continuations of a converged checkpoint can use start=0,
    # end=1 so the terms are fully on from the first step.
    lpips_ramp_start: int = 2000
    lpips_ramp_end: int = 8000
    occ_ramp_start: int = 5000
    occ_ramp_end: int = 8000
    # --- Flow-keyed motion classification (needs data.load_flow) ---
    # Key the covt near-static gate on the residual-flow prior instead of the model's own
    # predicted ms3 speed (which is self-referential: motion the model fails to fit reads as
    # static). Where the prior is invalid the predicted-speed gate still applies;
    # covt_scale_veto applies in both cases.
    covt_flow_gate: bool = False
    # Residual-flow static/mover threshold in px/s at the training resolution (px/s rather
    # than px/frame, since native fps varies across datasets). Calibrate per dataset.
    flow_motion_thresh: float = 30.0
    # Hinge keeping flow-classified movers' sigma_t within [mover_band_lo, mover_band_hi]
    # seconds: visible at novel in-between times, yet short enough to stay sharp. Applies to
    # movers only (before the scale veto); statics get no gradient from this term.
    w_mover_band: float = 0.0
    mover_band_lo: float = 0.03
    mover_band_hi: float = 0.10
    # Degree-weighted L1 on flow-classified statics' ms3 coefficients (block d weighted by d,
    # so higher-order terms are penalized most) -> near-zero polynomial motion for statics.
    w_ms3_static: float = 0.0
    # BCE on the static-bit gate vs the flow label (static = flow_speed < flow_motion_thresh).
    # Requires static_bit, covt_flow_gate and data.load_flow.
    w_static: float = 0.0
    # Draw the LPIPS view subset from novel (non-input) frames only: same budget, denser
    # novel-view perceptual signal (input-time frames are already well fit).
    lpips_novel_only: bool = False


@dataclass
class TrainConfig:
    """Top-level training config: model, Gaussian decode, causal/streaming and logging options."""

    base_checkpoint: str = ""      # pretrained VGGT-Omega weights (required by the 4D trainer)
    resume: str = ""               # explicit resume ckpt; otherwise auto-detects output_dir/ckpt/latest.pt
    output_dir: str = "outputs/nvs_stage1"
    # Static trainer only: full-resolution Gaussian decode branch, SH degree of the Gaussian
    # colours, and whether Gaussian means are detached from the depth head.
    gs_fullres_decode: bool = False
    sh_degree: int = 4
    detach_means: bool = True
    # FreeTimeGS motion model: ms3_deg = position-motion polynomial degree (1 = linear
    # velocity), omega_deg = angular-velocity polynomial degree (0 = no rotation). 4DGT uses 4/2.
    ms3_deg: int = 1
    omega_deg: int = 0
    # AnySplat-style NVS: trainable "student" depth head (-> learnable Gaussian means), a frozen
    # depth "teacher" (distillation anchor) and a full-resolution Gaussian head. False = small
    # Gaussian branch on the frozen shared depth head.
    gs_student: bool = False
    # Fine-tune the aggregator (patch_embed frozen, lr * backbone_lr_mult) with a frozen
    # deepcopy teacher for distillation. Requires gs_student. False = frozen backbone.
    train_backbone: bool = False
    # Gradient-checkpoint the aggregator blocks (needed to fit full-backbone backprop in
    # memory). Only takes effect with train_backbone.
    agg_use_checkpoint: bool = True
    # Spatial decimation of pixel-aligned Gaussians: keep one per (stride x stride) block, so
    # the count is num_input * (H/stride) * (W/stride). 1 = one Gaussian per pixel.
    gaussian_stride: int = 1
    # TLoD multiscale path (bidirectional): MultiScale4D calls the aggregator on three strided
    # frame subsets (local/detail/global), magic-filters each level and concatenates the
    # Gaussians. Requires gs_student; incompatible with causal and anchor_scale.
    multiscale: bool = False
    # magic_filter density reduction (4DGT): keep the magic_num most-opaque pixels per
    # magic_patch x magic_patch block per frame (per level). magic_patch must divide H and W.
    magic_num: int = 10
    magic_patch: int = 16
    # --- Causal/streaming training (GCA-style, single-scale; excludes multiscale) ---
    # Frame-block-causal inter-frame attention: the first anchor_frames inputs attend
    # bidirectionally among themselves (the init/scale block); every later frame attends the
    # anchor block plus a sliding window of the most recent frames. The window size is sampled
    # per step in [causal_window_min, causal_window_max] for robustness to the inference
    # window. Targets are rendered causally: the view at time tau uses only Gaussians from
    # input frames with timestamp <= tau (the anchor block is always included).
    causal: bool = False
    anchor_frames: int = 8
    causal_window_min: int = 16
    causal_window_max: int = 56
    # Normalize GT camera translations per sample by s = median teacher depth over the ANCHOR
    # frames (teacher run on those frames only, matching streaming init) and unproject with the
    # raw student depth. Replaces the per-window extent/median auto-scale, which is neither
    # causal nor stable for an accumulated Gaussian set. Required when causal=True.
    anchor_scale: bool = False
    # Replace the frozen-teacher anchor scale with the live student's anchor-only depth after
    # self_scale_warmup steps. The chosen source is recorded in the checkpoint contract.
    self_scale: bool = False
    self_scale_warmup: int = 500
    # Spatial rasterizer: "3dgs" or "2dgs". Recorded in the checkpoint contract.
    renderer: str = "3dgs"
    # Sparse re-emission (render-time keyframe emission dropout). Per step a stride K is drawn
    # from emit_stride_set; non-anchor input frames keep their Gaussians in the render only
    # every K-th frame (random phase; the anchor block is always kept). Dropped frames'
    # Gaussians render at zero opacity, while the regularizers still see the full set. Targets
    # in a gap must be explained by older kept emissions, so persistence (sigma_t, motion over
    # K-frame gaps) becomes loss-bearing, as in keyframe-interval streaming. (1,) = off.
    # Requires causal=True; max stride <= num_input - anchor_frames.
    emit_stride_set: tuple[int, ...] = (1,)
    # Ramp P(apply a sampled stride) linearly over [emit_ramp_start, emit_ramp_end]: stride 1
    # before start, a sampled stride every step after end (the set may include 1 for mixing).
    # end <= start = on from emit_ramp_start.
    emit_ramp_start: int = 0
    emit_ramp_end: int = 0
    # Static bit: one extra gs-head channel decoded as a static-vs-dynamic gate. A static
    # Gaussian's cov_t is set to the duration ceiling and its motion polynomial zeroed, making
    # persistence a classification (supervised by the flow residual via loss.w_static).
    # Warm-start safe (zero-init channel + decode shift = gate off). Evaluation must decode
    # with the same setting (--static_bit). Single-scale gs_student path only.
    static_bit: bool = False
    # Evicted special-token retention: the frame-block-causal mask gains a third segment, so
    # every frame also attends the special (camera + register) tokens of frames evicted from
    # the sliding window. A cheap long-range memory (a few tokens per frame) that helps
    # recognize revisits, following lingbot-map's cross-frame special-token cache.
    # Register-type blocks retain the full past. Requires causal=True; streaming inference
    # must set the same flag. Mutually exclusive with scene memory.
    causal_keep_specials: bool = False
    # Bounded scene memory over evicted patch features (models/layers/scene_memory.py). Each
    # evicted frame's patch KV is pooled to scene_mem_grid^2 tokens, novelty-filtered against the
    # pooled anchor block and the previously evicted frame (parameter-free), and appended to a
    # per-global-block ring of scene_mem_tokens KV slots (fixed size, O(1) per frame). Queries
    # read the ring through a per-block, per-head tanh gate (zero-init -> exact warm start;
    # trained at the head LR). scene_mem_tokens = 0 disables it.
    # scene_mem_novelty: fraction of candidates dropped per frame in centered-cosine space;
    # after a fixed duplicate ceiling rejects re-sightings, the round((1-novelty)*grid^2) most
    # novel tokens are kept, so the write rate is ~(1 - novelty). 0 = keep all (uniform ring).
    # Novelty > 0 requires batch_size == 1. Mutually exclusive with causal_keep_specials.
    # All scene-memory settings are recorded in the checkpoint contract; evaluation must match.
    scene_mem_tokens: int = 0
    scene_mem_grid: int = 4
    scene_mem_novelty: float = 0.0
    # scene_mem_gate_init: initial value of the read gate (in [0, 0.5)). A non-zero value gives
    # up the exact warm start for a read that is active from the first step
    # (tanh(0.05) ~ 5% additive read); a zero gate still gives an exact warm start.
    # scene_mem_adapter: identity-initialized per-global-block linear adapters on the memory
    # K/V, a learnable alignment a scalar gate cannot provide (identity = exact no-op at init).
    scene_mem_gate_init: float = 0.0
    scene_mem_adapter: bool = False
    # Render-feedback input: build the aggregator's FeedbackEmbed (zero-init -> exact no-op at
    # init) and feed each frame [rgb, err, alpha] of the causal prefix (strictly before the
    # frame, emission mask applied) rendered at the frame's own view. Adds a no-grad forward
    # plus per-frame feedback renders on steps where any frame gets real feedback. At inference
    # the input is free: streaming already renders each incoming frame from the persistent set.
    # Requires causal=True, gs_student, anchor_scale, single-scale.
    feedback_input: bool = False
    # Per-frame probability that a non-anchor frame receives real feedback; otherwise the
    # empty-map default (feedback dropout, keeping the model usable when the map has nothing
    # behind a frame). Anchor frames always get the empty-map default. In (0, 1].
    feedback_p: float = 0.5
    # Ramp P(this step uses real feedback at all) over [start, end]; before start the feedback
    # pass is skipped entirely. end <= start = on from feedback_ramp_start.
    feedback_ramp_start: int = 0
    feedback_ramp_end: int = 0
    # Density reduction for the single-scale Gaussian4DPredictor: keep the magic_num
    # most-opaque pixels per magic_patch block per frame (same magic_filter as the TLoD path)
    # instead of gaussian_stride decimation. Mutually exclusive with gaussian_stride > 1.
    use_magic_predictor: bool = False
    # Gaussian scale bounds and degree-0 velocity bound (world units, world units/s). With
    # anchor_scale the world unit is the median anchor scene depth; watch the logged s_anchor
    # and retune if it is far from 1.
    gs_scale_min: float = 0.001
    gs_scale_max: float = 0.03
    gs_velocity_max: float = 3.0
    # Temporal-lifespan decode of the duration channel (seconds). The linear decode caps
    # sigma_t at gs_duration_max / 2, so Gaussians expire shortly after their frame and cannot
    # be reused when a stream revisits a region. gs_duration_log=True interpolates in log
    # space (warm-start safe: short durations stay short) and is meant to be paired with
    # gs_duration_max ~ 4e3; the motion-gated covt regularizer then grows near-static
    # lifespans toward the ceiling while moving content stays photometric.
    gs_duration_max: float = 4.0
    gs_duration_log: bool = False
    # Post-decode duration floor (seconds; 0 = off) that keeps every Gaussian visible at
    # novel-time midpoints between inputs. E.g. 0.09 for 15 fps windows (sigma_t 0.045 s; at
    # that frame rate a Gaussian with sigma_t below ~0.027 s is culled at every novel time).
    # Evaluation must pass the same --duration_floor.
    gs_duration_floor: float = 0.0
    # Motion-coefficient decode options: per-degree decay (coefficient d scaled by
    # max / mult**d) and small-coefficient deadzones (|coeff| < clamp -> 0; 0 = off; the
    # released 4DGT decode uses 1e-4).
    gs_ms3_downmax_mult: float = 4.0
    gs_omega_downmax_mult: float = 4.0
    gs_ms3_clamp: float = 0.0
    gs_omega_clamp: float = 0.0
    # Residual colour: decode colour as source pixel + predicted residual instead of an
    # absolute sigmoid (as in WorldMirror/NeoVerse). Needs gs_scale_footprint (the path that
    # carries per-Gaussian source ids).
    gs_pixel_color: bool = False
    # Footprint-relative scales: scale = pixel footprint (depth / focal) x a bounded multiplier
    # in [gs_footprint_mult_min, gs_footprint_mult_max], capped at gs_footprint_cap world units,
    # instead of one global [gs_scale_min, gs_scale_max] band for all depths.
    gs_scale_footprint: bool = False
    gs_footprint_mult_min: float = 0.25
    gs_footprint_mult_max: float = 8.0
    gs_footprint_cap: float = 0.12
    # Camera alignment (cf. 4DGT's align_cameras): express every window's cameras in the
    # anchor block's average frame (orientation + origin). Anchor-based, hence consistent for
    # streaming (the anchor block, and so a stream's canonical frame, is fixed). Scale stays
    # with s_anchor. Evaluation must pass the same --align_cameras.
    align_cameras: bool = False
    # magic_filter coverage quota (0 = off): reserve a slot for the top-1 pixel of every
    # (coverage x coverage) sub-cell before opacity ranking fills the rest, bounding
    # intra-patch coverage gaps at ~coverage px (pure top-k clusters and leaves holes).
    # Requires magic_num >= (magic_patch / coverage)^2; 4 is a reasonable value. Selection
    # only (warm-start safe), but evaluation must match (--magic_coverage).
    magic_coverage: int = 0
    # Weights-only warm-start from a prior 4D checkpoint, applied on top of base_checkpoint.
    # The gs head's output projection is remapped block-wise from the source's motion degrees
    # to (ms3_deg, omega_deg) (see warmstart.remap_gs_output_channels). "" = base only.
    warmstart_from: str = ""
    # Motion degrees of the warm-start SOURCE checkpoint; they must equal the degrees that
    # checkpoint was trained with. Defaults 2/1; sources trained with ms3_deg=4/omega_deg=2
    # must override them (the remap asserts on a channel-count mismatch).
    warmstart_old_ms3_deg: int = 2
    warmstart_old_omega_deg: int = 1
    background_color: tuple[float, float, float] = (1.0, 1.0, 1.0)   # render background RGB
    batch_size: int = 1            # scenes per GPU
    num_workers: int = 4
    log_every: int = 20
    ckpt_every: int = 1000
    # Keep only the last N immutable step_*.pt checkpoints (latest.pt is always kept). With a
    # trainable backbone each checkpoint is large (params + AdamW states). 0 = keep all.
    ckpt_keep_last: int = 3
    viz_every: int = 500
    seed: int = 0
    wandb_project: str = ""        # "" = no Weights & Biases logging
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    # Section for the experimental CausalFuse trainer (train_causalfuse.py parses this dict into
    # its own CausalFuseTrainConfig); kept as an opaque dict here.
    causalfuse: dict = field(default_factory=dict)


def load_config(path: str) -> TrainConfig:
    import yaml

    with open(path) as f:
        raw = yaml.safe_load(f) or {}

    data = DataConfig(**{**raw.pop("data", {})}) if "data" in raw else DataConfig()
    optim = OptimConfig(**raw.pop("optim", {})) if "optim" in raw else OptimConfig()
    loss = LossConfig(**raw.pop("loss", {})) if "loss" in raw else LossConfig()
    cfg = TrainConfig(data=data, optim=optim, loss=loss, **raw)
    cfg.data.image_shape = tuple(cfg.data.image_shape)
    cfg.background_color = tuple(cfg.background_color)
    cfg.emit_stride_set = tuple(cfg.emit_stride_set)
    return cfg
