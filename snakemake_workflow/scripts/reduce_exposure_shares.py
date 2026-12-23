"""Reduce pass-1 exposure batches into global per-country shares before pass 2.

Sums every batch's (people moved, safe land pixels) per (slr_intensity, country), then
share = people per safe land pixel where there is one (compute_exposure_analysis.divide_shares).
Must finish before any pass-2 batch starts: retreat/avoid tasks need the globally-reduced share.

Usage:
    python reduce_exposure_shares.py \\
        --parts .../exposure/pass1_batch_000.json .../exposure/pass1_batch_001.json \\
        --out .../exposure/shares_by_intensity.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analysis"))

from compute_exposure_analysis import divide_shares  # noqa: E402


def main() -> None:
    """Write the globally-reduced per-country shares as JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--parts", nargs="+", required=True, help="every pass-1 batch's output JSON")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    part_paths = args.parts
    missing = [p for p in part_paths if not Path(p).exists()]
    if missing:
        raise SystemExit(f"pass-1 part files missing: {missing}")

    parts = []
    for p in part_paths:
        with open(p, encoding="utf-8") as f:
            parts.append(json.load(f))
    shares = divide_shares(parts)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(shares, f)
    n_shares = sum(len(v) for v in shares.values())
    print(f"Reduced {len(part_paths)} pass-1 parts -> {out_path} ({n_shares} (slr_intensity, iso) shares)")


if __name__ == "__main__":
    main()
