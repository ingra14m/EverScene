#!/usr/bin/env python3
"""One table over every method that has been scored on the 128-frame protocol.

Rebuilt from ``records.jsonl`` rather than from each run's ``summary.json``: the
summaries come from different evaluators whose aggregation conventions differ,
whereas the per-frame records share one schema. Aggregation is 4DGT's -- frame ->
clip mean -> unweighted dataset mean -> Avg-2 as the unweighted mean of the two
dataset means.

Each method is read from ``<outputs>/baselines/<method>`` (as written by
``baselines/run_all.sh``); EverScene is read from ``<outputs>/streaming_eval``, the
default output of ``scripts/evaluation/run_streaming.py``.

Rows with fewer than the full 10 clips are printed with their clip count so a
partial run can never be mistaken for a complete one.

    python baselines/collect_results.py            # text table
    python baselines/collect_results.py --latex    # LaTeX body rows
"""

from __future__ import annotations

import argparse
import collections
import json
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
METRICS = ("psnr", "ssim", "lpips_alex", "lpips_vgg")
TUM_CLIPS = {"desk", "talk", "rotate"}

# label, output dir (relative to --outputs), causal?
SOURCES = [
    ("AnySplat", "baselines/anysplat", False),
    ("CUT3R", "baselines/cut3r", False),
    ("FSM 4D-LVSM", "baselines/fsm", False),
    ("MoVieS", "baselines/movies", False),
    ("NoPo4D", "baselines/nopo4d", False),
    # NeoVerse predicts one Gaussian per pixel, several times the per-frame primitive budget
    # of EverScene (top-64 per 16x16 patch). The gs_keep=0.40 row subsamples NeoVerse's
    # splats to a budget closer to EverScene's; both rows are listed for comparison.
    ("NeoVerse (recon)", "baselines/neoverse", False),
    ("NeoVerse @0.4 dens.", "baselines/neoverse_thin40", False),
    ("DGGT", "baselines/dggt", False),
    ("4DGT", "baselines/4dgt", False),
    ("EverScene (ours)", "streaming_eval", True),
]


def clip_means(path: Path) -> dict[str, dict[str, float]] | None:
    records = path / "records.jsonl"
    if not records.exists():
        return None
    grouped: dict[str, list[dict]] = collections.defaultdict(list)
    for line in records.open():
        row = json.loads(line)
        # The EverScene streaming evaluator emits several modes and scopes per frame;
        # the table row is the online pass scored on the novel-time scope. Every other
        # evaluator writes one record per scored frame and these keys are absent.
        if row.get("mode") and row["mode"] != "stream_online":
            continue
        if row.get("scope") and row["scope"] != "time":
            continue
        grouped[row["clip"]].append(row)
    return {clip: {m: statistics.fmean([r[m] for r in rows if r.get(m) is not None])
                   for m in METRICS if any(r.get(m) is not None for r in rows)}
            for clip, rows in grouped.items()} or None


def dataset_mean(means: dict, tum: bool) -> dict | None:
    subset = [v for c, v in means.items() if (c in TUM_CLIPS) == tum]
    if not subset:
        return None
    return {m: statistics.fmean([v[m] for v in subset if m in v])
            for m in METRICS if any(m in v for v in subset)}


def resources(path: Path) -> dict:
    summary = path / "summary.json"
    if not summary.exists():
        return {}
    system = json.load(summary.open()).get("system", {})
    peaks = [v.get("peak_cuda_bytes") for v in system.values() if v.get("peak_cuda_bytes")]
    prims = [v.get("n_gaussians") for v in system.values() if v.get("n_gaussians")]
    selfq = [v.get("self_query_psnr") for v in system.values()
             if v.get("self_query_psnr") is not None]
    return {"vram_gb": max(peaks) / 2 ** 30 if peaks else None,
            "primitives": max(prims) if prims else None,
            "self_query": statistics.fmean(selfq) if selfq else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs", default=str(REPO_ROOT / "outputs"))
    parser.add_argument("--latex", action="store_true")
    args = parser.parse_args()
    root = Path(args.outputs)

    rows = []
    for label, directory, causal in SOURCES:
        means = clip_means(root / directory)
        if not means:
            rows.append((label, causal, None, None, None, 0, {}))
            continue
        tum, dyc = dataset_mean(means, True), dataset_mean(means, False)
        avg = ({m: (tum[m] + dyc[m]) / 2 for m in METRICS if m in tum and m in dyc}
               if tum and dyc else None)
        rows.append((label, causal, tum, dyc, avg, len(means), resources(root / directory)))

    def cell(v):
        if not v:
            return f"{'--':^26s}"
        return (f"{v['psnr']:5.2f} / {v.get('ssim', float('nan')):.3f} / "
                f"{v.get('lpips_alex', float('nan')):.3f}")

    if not args.latex:
        print(f"{'Method':18s} C {'TUM (3)':^26s} {'DyCheck (7)':^26s} "
              f"{'Avg-2':^26s} {'clips':>5s} {'VRAM':>7s} {'selfQ':>6s}")
        print("-" * 125)
        for label, causal, tum, dyc, avg, n, res in rows:
            vram = f"{res['vram_gb']:.1f}G" if res.get("vram_gb") else "--"
            selfq = f"{res['self_query']:.1f}" if res.get("self_query") else "--"
            flag = "Y" if causal else "n"
            note = "" if n in (0, 10) else "  <-- PARTIAL"
            print(f"{label:18s} {flag} {cell(tum):^26s} {cell(dyc):^26s} "
                  f"{cell(avg):^26s} {n:5d} {vram:>7s} {selfq:>6s}{note}")
        print("\nPSNR / SSIM / LPIPS-alex.  C = causal.  selfQ = self-query ceiling (dB), "
              "the model's own\nre-render of an already-ingested input view; a row scoring "
              "at its ceiling is model-limited,\nnot harness-limited.")
        return

    for label, causal, tum, dyc, avg, n, _ in rows:
        if not avg:
            continue
        mark = r"\cmark" if causal else r"\xmark"
        def tri(v):
            return (f"{v['psnr']:.2f} & {v.get('ssim', 0):.3f} & "
                    f"{v.get('lpips_alex', 0):.3f}\\,/\\,{v.get('lpips_vgg', 0):.3f}")
        print(f"{label} & {mark} & {tri(tum)} & {tri(dyc)} & {tri(avg)} \\\\"
              + (f"  % only {n}/10 clips" if n != 10 else ""))


if __name__ == "__main__":
    main()
