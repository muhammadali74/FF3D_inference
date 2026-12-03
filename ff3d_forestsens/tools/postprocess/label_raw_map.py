#!/usr/bin/env python3
"""Label an uncleaned map (e.g. GLIM map.pcd) from its segmented cleaned map.

Cleaning removes real foliage points, so the uncleaned map is labelled too:
  1. crop it to the same circle the cleaning step used (crop_polygon.json:
     circle_center_xy, circle_radius_m),
  2. give every raw point the labels of its nearest point in the segmented
     cleaned map (output of propagate_labels.py),
  3. add `nn_dist` (metres to that nearest labelled point) so labels far from
     any cleaned point can be filtered, e.g. keep nn_dist < 0.1.

    python label_raw_map.py map.ply crop_polygon.json map_clean_ff3d.ply map_ff3d.ply
"""
import argparse
import json

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

LABELS = [("semantic_pred", "i4"), ("instance_pred", "i4"), ("score", "f4")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", help="uncleaned map as .ply (see pcd_to_ply.py)")
    ap.add_argument("crop_json", help="crop_polygon.json written by the cleaning step")
    ap.add_argument("labelled_clean", help="segmented cleaned map (*_map_clean_ff3d.ply)")
    ap.add_argument("out", help="output .ply")
    a = ap.parse_args()

    c = json.load(open(a.crop_json))
    cx, cy = c["circle_center_xy"]
    r = c["circle_radius_m"]
    o = PlyData.read(a.raw)["vertex"].data
    inside = (o["x"] - cx) ** 2 + (o["y"] - cy) ** 2 <= r * r
    o = o[inside]
    p = PlyData.read(a.labelled_clean)["vertex"].data
    O = np.c_[o["x"], o["y"], o["z"]].astype(np.float64)
    P = np.c_[p["x"], p["y"], p["z"]].astype(np.float64)
    print(f"raw {len(inside)} pts, inside {r} m circle {len(O)} | labelled clean map {len(P)} pts")
    print("raw-in-circle bounds", O.min(0).round(3), O.max(0).round(3))
    print("clean bounds        ", P.min(0).round(3), P.max(0).round(3))
    d, idx = cKDTree(P).query(O, k=1, workers=-1)
    print(f"nn_dist: median {np.median(d) * 1000:.1f} mm, p90 {np.percentile(d, 90) * 1000:.1f} mm, "
          f"p99 {np.percentile(d, 99) * 1000:.1f} mm, max {d.max() * 1000:.0f} mm | exact {(d < 1e-5).mean() * 100:.1f}%, "
          f"<2cm {(d < 0.02).mean() * 100:.1f}%, <10cm {(d < 0.10).mean() * 100:.1f}%")

    keep = [(n, t) for n, t in o.dtype.descr if n not in dict(LABELS) and n != "nn_dist"]
    out = np.empty(len(o), dtype=keep + [("nn_dist", "f4")] + LABELS)
    for n, _ in keep:
        out[n] = o[n]
    out["nn_dist"] = d
    for n, _ in LABELS:
        out[n] = p[n][idx]
    PlyData([PlyElement.describe(out, "vertex")], text=False).write(a.out)
    sem = dict(zip(*[x.tolist() for x in np.unique(out["semantic_pred"], return_counts=True)]))
    print("semantic counts:", sem, "| wrote", a.out)


if __name__ == "__main__":
    main()
