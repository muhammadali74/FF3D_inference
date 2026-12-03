#!/usr/bin/env python3
"""Thin a PLY to one ORIGINAL point per voxel (no averaging; coordinates untouched).

Used to run FF3D on a lighter copy of a very dense cloud; labels are then copied
back to every original point with propagate_labels.py. Writes x, y, z as float64.

    python thin.py map_clean.ply map_clean_3cm.ply 0.03
    python thin.py map_clean.ply - 0.03        # only report the reduction
"""
import argparse

import numpy as np
from plyfile import PlyData


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="input .ply")
    ap.add_argument("dst", help="output .ply, or - to only print the reduction")
    ap.add_argument("voxel", type=float, help="voxel edge length in metres (e.g. 0.03)")
    a = ap.parse_args()

    v = PlyData.read(a.src)["vertex"].data
    P = np.c_[v["x"], v["y"], v["z"]].astype(np.float64)
    k = np.floor((P - P.min(0)) / a.voxel).astype(np.int64)
    if (k.max(0) >= 1 << 21).any():
        raise ValueError("cloud too large for this voxel size (more than 2^21 voxels along an axis)")
    key = (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]
    _, first = np.unique(key, return_index=True)
    Q = P[np.sort(first)]
    print(f"voxel {a.voxel} m: {len(P)} -> {len(Q)} points ({100 * len(Q) / len(P):.1f}%)")
    if a.dst != "-":
        hdr = f"ply\nformat binary_little_endian 1.0\nelement vertex {len(Q)}\nproperty double x\nproperty double y\nproperty double z\nend_header\n"
        with open(a.dst, "wb") as f:
            f.write(hdr.encode())
            Q.astype("<f8").tofile(f)
        print("wrote", a.dst)


if __name__ == "__main__":
    main()
