"""
Plot training reward curves from the JSON produced by scripts/train.py.

Usage::

    python scripts/plot_curves.py artifacts/training/curves_<ts>.json
    python scripts/plot_curves.py --overlay artifacts/training/curves_<ts>.json \\
                                   artifacts/baselines/heuristic_<ts>.json \\
                                   artifacts/baselines/random_<ts>.json

Outputs:
  - A PNG plot at artifacts/plots/training_curve.png (default).
  - A text-only summary table printed to stdout, so the script is still
    useful when matplotlib is not installed.

Why this exists
---------------
The hackathon rubric gives 20 points for "Showing Improvement in Rewards".
This script turns the training log into the single chart we drop into the
pitch deck (slide 4). It also verifies the training log schema is well
formed so we catch bugs before pitch day.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple


def _load_curve_file(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _extract_series(payload: Dict[str, Any]) -> Tuple[List[int], List[float], List[float], List[float]]:
    """Return (iterations, means, stds, completion_rates) from a curves file."""
    curves = payload.get("curves", [])
    iters = [c["iteration"] for c in curves]
    means = [c["mean_reward"] for c in curves]
    stds = [c.get("std_reward", 0.0) for c in curves]
    comps = [c.get("completion_rate", 0.0) for c in curves]
    return iters, means, stds, comps


def _baseline_hline(path: str) -> Optional[Tuple[str, float]]:
    """Extract a single mean-reward number from a baseline JSON to render
    as a horizontal reference line on the plot."""
    payload = _load_curve_file(path)
    overall = payload.get("summary", {}).get("_overall", {})
    mean = overall.get("mean")
    if mean is None:
        return None
    label = payload.get("policy", os.path.basename(path))
    return (f"{label} baseline ({mean:.3f})", float(mean))


def _print_text_summary(payload: Dict[str, Any], path: str) -> None:
    curves = payload.get("curves", [])
    if not curves:
        print(f"No curves in {path}.")
        return
    print(f"\n=== {path} ===")
    print(f"{'iter':>5} | {'mean':>8} | {'std':>8} | {'completed':>10} | {'notes'}")
    print("-" * 80)
    for c in curves:
        print(
            f"{c['iteration']:>5} | {c['mean_reward']:>8.4f} | "
            f"{c.get('std_reward', 0.0):>8.4f} | {c.get('completion_rate', 0.0):>10.2%} | "
            f"{c.get('notes', '')[:40]}"
        )
    # Headline improvement
    first = curves[0]["mean_reward"]
    last = curves[-1]["mean_reward"]
    delta = last - first
    print(f"\nHeadline: {first:.3f} -> {last:.3f} (Δ {delta:+.3f})")


def _make_plot(
    payloads: List[Tuple[str, Dict[str, Any]]],
    baselines: List[Tuple[str, float]],
    out_path: str,
) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")  # headless
        import matplotlib.pyplot as plt
    except ImportError:
        print("[warn] matplotlib not installed — skipping plot.")
        return

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig, (ax_r, ax_c) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    for path, payload in payloads:
        iters, means, stds, comps = _extract_series(payload)
        label = payload.get("meta", {}).get("args", {}).get("mode", "train")
        label += f" [{os.path.basename(path)}]"
        # Mean reward with shaded std
        ax_r.plot(iters, means, marker="o", linewidth=1.5, label=label)
        upper = [m + s for m, s in zip(means, stds)]
        lower = [max(0.0, m - s) for m, s in zip(means, stds)]
        ax_r.fill_between(iters, lower, upper, alpha=0.15)
        # Completion rate
        ax_c.plot(iters, comps, marker="s", linewidth=1.5, label=label)

    for name, v in baselines:
        ax_r.axhline(v, linestyle="--", linewidth=1, alpha=0.7, label=name)

    ax_r.set_ylabel("Mean final score (0-1)")
    ax_r.set_title("Training reward curve — Mana Mitra")
    ax_r.grid(True, alpha=0.3)
    ax_r.set_ylim(0.0, 1.0)
    ax_r.legend(loc="lower right", fontsize=8)

    ax_c.set_xlabel("Iteration")
    ax_c.set_ylabel("Task completion rate")
    ax_c.grid(True, alpha=0.3)
    ax_c.set_ylim(0.0, 1.05)
    ax_c.legend(loc="lower right", fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved plot -> {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot training reward curves.")
    parser.add_argument("curves", nargs="+", help="Curve JSON file(s) produced by train.py")
    parser.add_argument(
        "--overlay", nargs="*", default=[],
        help="Baseline JSON files (from baselines.py) to draw as horizontal lines.",
    )
    parser.add_argument(
        "--out", default="artifacts/plots/training_curve.png",
        help="Output PNG path",
    )
    args = parser.parse_args()

    payloads = [(p, _load_curve_file(p)) for p in args.curves]
    baselines: List[Tuple[str, float]] = []
    for b in args.overlay:
        hl = _baseline_hline(b)
        if hl is not None:
            baselines.append(hl)

    # Always print the text summary so this tool is useful without matplotlib.
    for path, payload in payloads:
        _print_text_summary(payload, path)

    _make_plot(payloads, baselines, args.out)


if __name__ == "__main__":
    main()
