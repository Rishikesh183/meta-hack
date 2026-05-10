"""
compress_plots.py — Shrink PNGs in artifacts/plots/ to fit HF Spaces' 100KB
binary file ceiling without LFS.

Strategy:
  1. Open each PNG.
  2. Quantize to a 256-color palette (huge size win, visually near-identical).
  3. Apply PIL's optimize=True and write back.
  4. If still > 95KB, downscale by 90% iteratively until it fits.

Usage:
    python training/scripts/compress_plots.py
"""

from __future__ import annotations
import os
import sys
from pathlib import Path
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
PLOTS_DIR = REPO_ROOT / "artifacts" / "plots"
TARGET_BYTES = 95 * 1024   # leave headroom under the 100KB hard limit
MAX_ITER = 6


def shrink_one(path: Path) -> tuple[int, int]:
    """Return (orig_size, new_size) in bytes."""
    orig = path.stat().st_size
    img = Image.open(path).convert("RGBA")

    # Step 1: flatten transparency onto white (charts don't need RGBA)
    if img.mode == "RGBA":
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")

    # Step 2: palette-quantize to 256 colors
    quantized = img.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG)
    quantized.save(path, format="PNG", optimize=True)

    # Step 3: if still too big, iteratively downscale
    iter_count = 0
    while path.stat().st_size > TARGET_BYTES and iter_count < MAX_ITER:
        with Image.open(path) as cur:
            scale = 0.85
            new_size = (max(1, int(cur.width * scale)), max(1, int(cur.height * scale)))
            cur = cur.convert("RGB").resize(new_size, Image.Resampling.LANCZOS)
            cur = cur.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG)
            cur.save(path, format="PNG", optimize=True)
        iter_count += 1

    new = path.stat().st_size
    return orig, new


def main():
    if not PLOTS_DIR.exists():
        print(f"❌ {PLOTS_DIR} does not exist")
        sys.exit(1)

    pngs = sorted(PLOTS_DIR.glob("*.png"))
    if not pngs:
        print(f"⚠️  No PNGs in {PLOTS_DIR}")
        return

    print(f"Compressing {len(pngs)} PNGs in {PLOTS_DIR} (target < {TARGET_BYTES // 1024}KB each):\n")
    total_orig = 0
    total_new = 0
    over_limit = []
    for p in pngs:
        orig, new = shrink_one(p)
        total_orig += orig
        total_new += new
        marker = "✓" if new <= TARGET_BYTES else "⚠"
        ratio = new / orig
        print(f"  {marker} {p.name:<35} {orig // 1024:>4} KB → {new // 1024:>4} KB  ({ratio:.0%})")
        if new > TARGET_BYTES:
            over_limit.append(p.name)

    print()
    print(f"Total: {total_orig // 1024} KB → {total_new // 1024} KB  ({total_new / total_orig:.0%})")
    if over_limit:
        print(f"\n⚠️  Still over {TARGET_BYTES // 1024}KB: {over_limit}")
        print("   Consider re-rendering these plots at lower DPI (e.g. dpi=120 in generate_plots.py).")
    else:
        print(f"\n✓ All PNGs ≤ {TARGET_BYTES // 1024}KB — safe to push to HF Space.")


if __name__ == "__main__":
    main()
