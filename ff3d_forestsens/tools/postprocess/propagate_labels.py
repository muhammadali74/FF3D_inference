#!/usr/bin/env python3
"""Copy FF3D labels from a (thinned) prediction onto every point of the original cloud.

Each original point takes semantic_pred / instance_pred / score from its nearest
predicted point. All original fields (x, y, z, intensity, ...) are written back
untouched. Prints a bounds / distance check so a frame mismatch is obvious.

    python propagate_labels.py map_clean.ply <scan>_round2.ply map_clean_ff3d.ply
"""
import argparse

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

LABELS = [("semantic_pred", "i4"), ("instance_pred", "i4"), ("score", "f4")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("orig", help="original full-resolution .ply")
    ap.add_argument("pred", help="FF3D output .ply (round_2_after_remove_noise_200/<scan>_round2.ply)")
    ap.add_argument("out", help="output .ply: original points + labels")
    a = ap.parse_args()

    o = PlyData.read(a.orig)["vertex"].data
    p = PlyData.read(a.pred)["vertex"].data
    O = np.c_[o["x"], o["y"], o["z"]].astype(np.float64)
    Pp = np.c_[p["x"], p["y"], p["z"]].astype(np.float64)
    print(f"original {len(O)} pts, prediction {len(Pp)} pts")
    print("orig bounds", O.min(0).round(3), O.max(0).round(3))
    print("pred bounds", Pp.min(0).round(3), Pp.max(0).round(3))
    d, idx = cKDTree(Pp).query(O, k=1, workers=-1)
    print(f"nn distance: median {np.median(d) * 1000:.2f} mm, p99 {np.percentile(d, 99) * 1000:.1f} mm, "
          f"max {d.max() * 1000:.1f} mm, exact matches {(d < 1e-5).mean() * 100:.1f}%")

    keep = [(n, t) for n, t in o.dtype.descr if n not in dict(LABELS)]
    out = np.empty(len(o), dtype=keep + LABELS)
    for n, _ in keep:
        out[n] = o[n]
    for n, _ in LABELS:
        out[n] = p[n][idx]
    PlyData([PlyElement.describe(out, "vertex")], text=False).write(a.out)
    u = np.unique(out["instance_pred"])
    sem = dict(zip(*[x.tolist() for x in np.unique(out["semantic_pred"], return_counts=True)]))
    print("trees:", int((u >= 0).sum()), "| semantic counts:", sem)
    print("wrote", a.out, "fields", out.dtype.names)


if __name__ == "__main__":
    main()
