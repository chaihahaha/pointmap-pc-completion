#!/usr/bin/env python3
"""Sanity checks for the CD conventions used in this repo.

- pytorch3d chamfer_distance(norm=1) is Manhattan L1, not sqrt-of-squared.
- calc_cd returns cd_p = average Euclidean distance and cd_t = sum of mean squared distances.
- cd_t >= 2 * cd_p^2 (Jensen), so cd_p^2 is NOT a valid conversion to cd_t.
"""
import math


def main():
    # 1) What does pytorch3d norm=1 actually compute?
    try:
        import torch
        from pytorch3d.loss import chamfer_distance as cd

        x = torch.zeros(1, 1, 3)
        y = torch.tensor([[[2.0, 3.0, 0.0]]])
        for norm in (1, 2):
            loss, _ = cd(x, y, norm=norm, single_directional=True)
            print(f"pytorch3d norm={norm}: {loss.item():.4f}")
        print(f"Euclidean sqrt(2^2+3^2): {math.sqrt(13):.4f}")
        print("=> norm=1 gives Manhattan (5.0), not sqrt-of-squared (3.606).\n")
    except Exception as exc:  # pragma: no cover
        print("pytorch3d check skipped:", repr(exc), "\n")

    # 2) cd_t lower bound for the reported Euclidean CD values.
    paper_cd_t = 0.75e-3  # PointSea Table 1, ShapeNet-55, cdl2*1e3
    scale = 0.573  # Completion3D GT max-norm mean / ShapeNet-55 unit sphere
    print(f"paper PointSea cd_t = {paper_cd_t * 1e3:.3f} (x1e3)")
    for name, cd_p_x1000 in [("PointSea (small)", 27.4192), ("Dense PointMap (small)", 18.7380)]:
        cd_p = cd_p_x1000 / 1e3
        lower = 2.0 * cd_p * cd_p
        print(
            f"{name:24s}: cd_p={cd_p_x1000:.4f}; 2*cd_p^2={lower*1e3:.3f} (x1e3); "
            f"ratio to paper={lower/paper_cd_t:.2f}; "
            f"scale-normalized lower bound={lower/(scale*scale)*1e3:.2f} (x1e3)"
        )
    print("\nNote: the lower bound already accounts for the two-direction sum in cd_t.")
    print("The exact cd_t depends on the error distribution and is >= this bound.")


if __name__ == "__main__":
    main()
