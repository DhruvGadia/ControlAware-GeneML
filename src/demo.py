"""An exact two-cutoff example of a switch in the limiting control group."""

import numpy as np

from .m2 import score


def example():
    """Return both scores for the positive direction of one invented feature."""
    target = np.array([[1.0], [3.0]])
    control_h = np.array([[0.0], [4.0]])
    control_a = np.array([[2.0], [2.0]])
    curves = score(target, control_h, control_a, calibration_size=1, cutoff_rank=1)
    return curves.audit(0, target, control_h, control_a)["1"]


def main():
    result = example()
    print("Synthetic example | one feature, positive direction")
    print("cutoff     H     A   limiting group")
    for cutoff, h, a, label in zip(
        result["oriented_thresholds"],
        result["h"],
        result["a"],
        result["limiting_source"],
        strict=True,
    ):
        print(f"{cutoff:6.1f}  {h:.2f}  {a:.2f}   {label}")
    print(f"M2 = {result['minimum_inside']:.2f} | reversed = {result['minimum_outside']:.2f}")


if __name__ == "__main__":
    main()
