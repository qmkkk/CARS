#!/usr/bin/env python3
"""Compare public VACSEM raw adders with their published CARS error miters."""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

from python.blif_sim import Blif


ROOT = Path(__file__).resolve().parents[1]
WIDTHS = (16, 32, 64)


def bit_names(prefix: str, width: int) -> list[str]:
    return [f"{prefix}[{bit:03d}]" for bit in range(width)]


def check_width(width: int, designs: list[str], samples: int, rng: random.Random) -> int:
    assets = ROOT / "formal" / "assets"
    miter_dir = assets / f"miters{width}"
    input_a, input_b = bit_names("a", width), bit_names("b", width)
    output = bit_names("o", width + 1)
    magnitude = bit_names("abs_err", width + 1)

    a_values = [rng.getrandbits(width) for _ in range(samples)]
    b_values = [rng.getrandbits(width) for _ in range(samples)]
    vectors = [
        ({name: (a >> bit) & 1 for bit, name in enumerate(input_a)}
         | {name: (b >> bit) & 1 for bit, name in enumerate(input_b)}, a + b)
        for a, b in zip(a_values, b_values)
    ]

    for design in designs:
        raw = Blif(assets / f"add{width}" / f"{design}.blif")
        er = Blif(miter_dir / "er" / f"{design}_er.blif")
        med = [Blif(miter_dir / "med" / f"{design}_med_{bit}.blif")
               for bit in range(width + 1)]
        for vector, (assignment, exact_sum) in enumerate(vectors):
            actual = raw.eval(assignment)
            approximate_sum = sum(actual[name] << bit for bit, name in enumerate(output))
            expected = abs(exact_sum - approximate_sum)
            observed_flag = er.eval(assignment)["miter"]
            observed_magnitude = sum(
                predicate.eval(assignment)[name] << bit
                for bit, (predicate, name) in enumerate(zip(med, magnitude))
            )
            if (observed_flag, observed_magnitude) != (int(expected > 0), expected):
                raise ValueError(
                    f"{width}-bit {design}, vector {vector}: expected "
                    f"(ER flag, error) = ({int(expected > 0)}, {expected}), "
                    f"got ({observed_flag}, {observed_magnitude})"
                )
    total = samples * len(designs)
    print(f"{width} bits: {total:,} raw-adder/miter comparisons agree.", flush=True)
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=500, help="input pairs per candidate")
    parser.add_argument("--seed", type=int, default=20261207, help="pseudorandom seed")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")

    config = json.loads((ROOT / "formal/config/campaign_v1.json").read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    try:
        total = sum(check_width(width, config[f"designs_{width}"], args.samples, rng)
                    for width in WIDTHS)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    print(f"{total:,} input pairs checked, with zero ER-flag or magnitude mismatches.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
