# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import copy
import warnings

import torch
import torch.nn as nn

from memento.models.aggregator import Aggregator
from memento.models.heads import CameraHead, DenseHead


class VGGTOmega(nn.Module):
    """VGGT-Omega model for camera and depth prediction, with optional (4D) Gaussian heads."""

    def __init__(
        self,
        patch_size: int = 16,
        embed_dim: int = 1024,
        enable_camera: bool = True,
        enable_depth: bool = True,
        enable_gaussian: bool = False,
        gs_fullres_decode: bool = False,
        sh_degree: int = 4,
        dynamic_4d: bool = False,
        ms3_deg: int = 1,
        omega_deg: int = 0,
        gs_student: bool = False,
        train_backbone: bool = False,
        agg_use_checkpoint: bool = False,
        feedback_input: bool = False,
        static_bit: bool = False,
        scene_mem_tokens: int = 0,
        scene_mem_grid: int = 4,
        scene_mem_novelty: float = 0.0,
        scene_mem_gate_init: float = 0.0,
        scene_mem_adapter: bool = False,
    ) -> None:
        super().__init__()

        # train_backbone (AnySplat-style): the aggregator is fine-tuned, so (a) checkpoint its
        # blocks to fit VRAM and (b) a FROZEN deepcopy teacher (built post-load via
        # build_frozen_teacher) provides the distillation anchor — the live aggregator can no
        # longer serve as the teacher once it carries gradients.
        self.train_backbone = train_backbone
        self.aggregator = Aggregator(
            patch_size=patch_size, embed_dim=embed_dim,
            use_checkpoint=(agg_use_checkpoint and train_backbone),
            enable_feedback=feedback_input,
            scene_mem_tokens=scene_mem_tokens,
            scene_mem_grid=scene_mem_grid,
            scene_mem_novelty=scene_mem_novelty,
            scene_mem_gate_init=scene_mem_gate_init,
            scene_mem_adapter=scene_mem_adapter,
        )
        _warn_if_rope_not_max(self.aggregator)
        self.camera_head = CameraHead(dim_in=2 * embed_dim) if enable_camera else None
        self.dynamic_4d = dynamic_4d
        self.ms3_deg = ms3_deg
        self.omega_deg = omega_deg
        # AnySplat-style NVS: a SEPARATE trainable "student" dense head (its own full DPT
        # decoder, init from the base depth head) predicts BOTH the depth that builds the
        # Gaussian means (so the render loss can move geometry) AND the full-res Gaussian
        # params. The base `dense_head` stays FROZEN as a depth "teacher" (distillation
        # anchor). This lifts the ceiling of frozen geometry plus a small Gaussian branch.
        self.gs_student = gs_student
        # Gaussian head channels. Static 3D: 1 opacity + adapter d_in (3 scale + 4 quat +
        # 3*(sh+1)^2 SH). Dynamic 4D (FreeTimeGS): 13 + 3*ms3_deg + 3*omega_deg = 1 opacity
        # + 3 scale + 4 quat + 3 rgb + 1 t-res + 1 cov_t + ms3(3*deg) + omega(3*deg)
        # (see UnifiedGaussian4DAdapter.D4); default 1/0 -> 16 (linear motion, no rotation).
        # static_bit: +1 static-logit channel (appended LAST — other indices unchanged).
        gs_output_dim = ((13 + 3 * ms3_deg + 3 * omega_deg + (1 if static_bit else 0))
                         if dynamic_4d else (1 + 7 + 3 * (sh_degree + 1) ** 2))
        if not enable_depth:
            self.dense_head = None
            self.dense_head_student = None
            self.gs_head = None
        elif gs_student:
            # AnySplat-faithful: TWO separate trainable DPT heads (each its own decoder) on the
            # shared frozen aggregator, plus a frozen teacher. (All are VGGT-Omega DenseHeads.)
            #  - teacher (frozen):   depth-only -> distillation anchor
            #  - student (trainable): depth-only -> builds the Gaussian means (learnable geometry)
            #  - gs_head (trainable): full-res Gaussian params (its depth output is unused/frozen)
            self.dense_head = DenseHead(dim_in=2 * embed_dim, patch_size=patch_size, enable_gaussian=False)
            self.dense_head_student = DenseHead(
                dim_in=2 * embed_dim, patch_size=patch_size, enable_gaussian=False,
                use_checkpoint=True,  # recompute DPT decode in backward -> bounded VRAM at 32 input
            )
            self.gs_head = DenseHead(
                dim_in=2 * embed_dim, patch_size=patch_size, enable_gaussian=True,
                gs_output_dim=gs_output_dim, gs_fullres_decode=True, use_checkpoint=True,
            )
        else:
            self.dense_head = DenseHead(
                dim_in=2 * embed_dim,
                patch_size=patch_size,
                enable_gaussian=enable_gaussian,
                gs_output_dim=gs_output_dim,
                gs_fullres_decode=gs_fullres_decode,
            )
            self.dense_head_student = None
            self.gs_head = None
        self.teacher_aggregator = None
        self.teacher_dense_head = None

    def build_frozen_teacher(self) -> None:
        """Snapshot a FROZEN bf16 deepcopy of the (already base-loaded) aggregator + depth head as
        the distillation teacher. MUST be called AFTER load_base_checkpoint (else it snapshots the
        random init — a silent garbage anchor). bf16 halves the ~3.6GB resident teacher; it only
        runs under no_grad+autocast so the precision is irrelevant for an anchor target."""
        assert self.gs_student and self.dense_head is not None, "frozen teacher needs gs_student"
        self.teacher_aggregator = copy.deepcopy(self.aggregator).bfloat16()
        self.teacher_dense_head = copy.deepcopy(self.dense_head).bfloat16()
        for m in (self.teacher_aggregator, self.teacher_dense_head):
            m.eval()
            for p in m.parameters():
                p.requires_grad_(False)
        # the teacher reads a frozen copy, so its own blocks need no checkpointing
        self.teacher_aggregator.use_checkpoint = False

    def train(self, mode: bool = True):
        """Keep the frozen teacher in eval() so the global model.train() can't reactivate
        its norm/dropout — a non-stationary teacher would make the distillation anchor wobble."""
        super().train(mode)
        if self.teacher_aggregator is not None:
            self.teacher_aggregator.eval()
            self.teacher_dense_head.eval()
        return self

    def forward(self, images: torch.Tensor, causal_ctx: dict | None = None,
                skip_teacher: bool = False,
                feedback: torch.Tensor | None = None,
                return_gs_fused: bool = False) -> dict[str, torch.Tensor]:
        """causal_ctx (see Aggregator.forward): switches the LIVE aggregator to frame-block-
        causal attention (causal streaming training). The frozen TEACHER intentionally stays
        bidirectional — it is a fixed depth anchor distilled from the base model, and better
        (bidirectional) teacher depth is standard KD; the anchor-scale normalization runs the
        teacher on the anchor frames only, matching what streaming inference can compute.

        skip_teacher: skip the full-window teacher pass (its ONLY consumers are the depth-
        distill loss and the predictor's depth_scale=None auto-scale). Once the distill weight has decayed
        to 0, the 64-frame bidirectional teacher forward is pure waste — but callers must ONLY
        skip when the predictor does not read teacher_depth for scaling (anchor_scale mode);
        train_4d owns that condition.

        feedback: per-frame map-render feedback (B, S, 5, H, W) for the LIVE aggregator
        only — the frozen teacher stays feedback-free (it is a fixed depth anchor of the
        base model, which never saw map renders).

        return_gs_fused: also return the gs head's fused DPT trunk feature as
        predictions["gs_fused"] (B, S, 256, H/4, W/4) — the per-Gaussian evidence the
        CausalFuse refine head pools. gs_student path only; off by default."""
        if len(images.shape) == 4:
            images = images.unsqueeze(0)

        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.autocast(device_type="cuda", dtype=amp_dtype):
            aggregated_tokens_list, patch_token_start = self.aggregator(
                images, causal_ctx=causal_ctx, feedback=feedback)

        final_tokens = aggregated_tokens_list[-1]
        if final_tokens is None:
            raise ValueError("Aggregator did not cache the final layer, which VGGTOmega needs.")

        predictions = {
            "camera_and_register_tokens": final_tokens[:, :, :patch_token_start].contiguous(),
        }
        with torch.autocast(device_type="cuda", enabled=False):
            if self.camera_head is not None:
                predictions["pose_enc"] = self.camera_head(
                    aggregated_tokens_list,
                    patch_token_start=patch_token_start,
                )

            if self.dense_head is not None and self.gs_student:
                # Teacher (frozen) depth = distillation anchor; no grad / no graph.
                if not skip_teacher:
                    if self.teacher_aggregator is not None:
                        # AnySplat-style: the teacher reads a FROZEN deepcopy of the aggregator, NOT
                        # the live (now-trainable) one — else the anchor tracks the student and the
                        # distillation degenerates. bf16 teacher -> run under autocast.
                        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=amp_dtype):
                            t_tokens, t_start = self.teacher_aggregator(images)
                            t_out = self.teacher_dense_head(
                                t_tokens, images=images, patch_token_start=t_start
                            )
                    else:
                        with torch.no_grad():
                            t_out = self.dense_head(
                                aggregated_tokens_list, images=images, patch_token_start=patch_token_start
                            )
                    predictions["teacher_depth"] = t_out[0].float()
                    predictions["teacher_depth_conf"] = t_out[1].float()
                # Student (trainable, depth-only): depth -> Gaussian means (learnable geometry).
                s_out = self.dense_head_student(
                    aggregated_tokens_list, images=images, patch_token_start=patch_token_start,
                    frames_chunk_size=4,
                )
                predictions["depth"] = s_out[0]
                predictions["depth_conf"] = s_out[1]
                # GS head (trainable, own decoder): full-res Gaussian params (its depth is unused).
                gs_out = self.gs_head(
                    aggregated_tokens_list, images=images, patch_token_start=patch_token_start,
                    frames_chunk_size=4, return_fused=return_gs_fused,
                )
                predictions["gaussian_params"] = gs_out[2]
                if return_gs_fused:
                    predictions["gs_fused"] = gs_out[3]
            elif self.dense_head is not None:
                dense_out = self.dense_head(
                    aggregated_tokens_list,
                    images=images,
                    patch_token_start=patch_token_start,
                )
                predictions["depth"] = dense_out[0]
                predictions["depth_conf"] = dense_out[1]
                if self.dense_head.enable_gaussian:
                    predictions["gaussian_params"] = dense_out[2]

        if not self.training:
            predictions["images"] = images
        return predictions


def _warn_if_rope_not_max(aggregator: nn.Module) -> None:
    for name, module in (("aggregator.patch_embed", aggregator.patch_embed), ("aggregator", aggregator)):
        rope_embed = getattr(module, "rope_embed", None)
        normalize_coords = getattr(rope_embed, "normalize_coords", None)
        if normalize_coords != "max":
            warnings.warn(
                f"{name} RoPE normalize_coords is {normalize_coords!r}; "
                "the released VGGT-Omega checkpoint was trained with 'max'.",
                stacklevel=2,
            )
