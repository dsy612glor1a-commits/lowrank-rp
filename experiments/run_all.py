"""Run all Part 3 numerical experiments."""

from __future__ import annotations

import argparse

from experiments import exp1_scaling, exp2_truncation_pareto, exp3_stability_and_phase


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run all Part 3 numerical experiments."
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use smaller cases for a fast end-to-end verification run.",
    )
    args = parser.parse_args()

    exp1_scaling.run(quick=args.quick)
    print()
    exp2_truncation_pareto.run(quick=args.quick)
    print()
    exp3_stability_and_phase.run(quick=args.quick)
    print("\nAll Part 3 experiments completed.")


if __name__ == "__main__":
    main()
