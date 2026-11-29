"""Weights-only warm-start from a checkpoint trained with different motion degrees.

The gs head's Gaussian output projection changes width with the motion degrees (e.g.
ms3_deg=2/omega_deg=1 -> D4=22, ms3_deg=4/omega_deg=2 -> D4=31). A plain
``load_state_dict(strict=False)`` either shape-mismatches that conv (reverting every channel to
random init) or, with a flat ``[:22] -> [:31]`` copy, writes the source's omega channels into the
new ms3 slots. The adapter channel layout is::

    [0:13]                        base   (opacity, scale3, quat4, rgb3, t_residual, cov_t)
    [13 : 13+3*ms3_deg]           ms3    (3 channels per degree)
    [13+3*ms3_deg : +3*omega_deg] omega  (3 channels per degree)
    [optional, last]              static logit (1 channel)

so ms3 and omega occupy different ranges in the source and target heads.
``remap_gs_output_channels`` copies block-wise: base 1:1, the first ``min(old, new)`` ms3 degrees
into the same leading ms3 slots, and the first ``min(old, new)`` omega degrees to the target's omega
start. Motion degrees that exist only in the target keep their fresh initialization, so the learned
motion coefficients land in the correct polynomial slots.
"""

import torch


def _layout(ms3_deg: int, omega_deg: int, static_bit: bool = False) -> dict:
    """Channel ranges in the adapter's D4 layout (must match UnifiedGaussian4DAdapter)."""
    base = (0, 13)
    ms3 = (13, 13 + 3 * ms3_deg)
    omega = (ms3[1], ms3[1] + 3 * omega_deg)
    static = (omega[1], omega[1] + (1 if static_bit else 0))
    return {"base": base, "ms3": ms3, "omega": omega, "static": static, "D4": static[1]}


def remap_gs_output_channels(
    new_w: torch.Tensor, new_b: torch.Tensor,   # the NEW conv's (D4_new,in,kh,kw) weight + (D4_new,) bias, IN-PLACE
    old_w: torch.Tensor, old_b: torch.Tensor,   # the source (D4_old,in,kh,kw) weight + (D4_old,) bias
    old_ms3_deg: int, old_omega_deg: int,
    new_ms3_deg: int, new_omega_deg: int,
    new_static_bit: bool = False,               # the NEW head carries the static-logit channel
    #                                             (appended last); the source has none, so it is
    #                                             zeroed and the decoded gate starts below the
    #                                             render threshold (warm-start no-op)
) -> None:
    """Block-wise copy the source gs-projection output channels into the new projection, IN-PLACE.
    new_w/new_b must already hold the new conv's fresh init; only the shared blocks are overwritten,
    so the genuinely-new motion degrees keep their fresh init."""
    lo = _layout(old_ms3_deg, old_omega_deg)
    ln = _layout(new_ms3_deg, new_omega_deg, static_bit=new_static_bit)
    assert old_w.shape[0] == lo["D4"] and new_w.shape[0] == ln["D4"], (
        f"channel-count mismatch: old_w {old_w.shape[0]} vs D4_old {lo['D4']}, "
        f"new_w {new_w.shape[0]} vs D4_new {ln['D4']}")
    assert old_w.shape[1:] == new_w.shape[1:], f"non-channel dims differ: {old_w.shape} vs {new_w.shape}"

    def cp(dst_rng, src_rng):
        d0, d1 = dst_rng
        s0, s1 = src_rng
        new_w[d0:d1].copy_(old_w[s0:s1])
        new_b[d0:d1].copy_(old_b[s0:s1])

    # base (13) 1:1
    cp(ln["base"], lo["base"])
    # ms3: first min(old,new) degrees (both start at channel 13)
    nm = min(old_ms3_deg, new_ms3_deg)
    if nm > 0:
        cp((ln["ms3"][0], ln["ms3"][0] + 3 * nm), (lo["ms3"][0], lo["ms3"][0] + 3 * nm))
    # omega: first min(old,new) degrees, mapped from OLD omega start to NEW omega start
    no = min(old_omega_deg, new_omega_deg)
    if no > 0:
        cp((ln["omega"][0], ln["omega"][0] + 3 * no), (lo["omega"][0], lo["omega"][0] + 3 * no))
    # static logit: the source has no such channel; zero it explicitly so the decoded gate
    # starts below the adapter's 0.5 render threshold regardless of the fresh init's values.
    if new_static_bit:
        s0, s1 = ln["static"]
        new_w[s0:s1].zero_()
        new_b[s0:s1].zero_()
