#!/usr/bin/env python3
"""Convert a binary PCD (float32 fields, e.g. a GLIM map.pcd) to an FF3D-ready PLY.

Writes x, y, z as float64 (no precision loss, no re-centring) and keeps the
intensity field as `scalar_intensity` when present. Non-finite points are dropped.

    python pcd_to_ply.py map.pcd map.ply
"""
import argparse

import numpy as np


def read_pcd(path):
    with open(path, "rb") as f:
        hdr = {}
        while True:
            line = f.readline().decode().strip()
            if not line or line.startswith("#"):
                continue
            k, *v = line.split()
            hdr[k] = v
            if k == "DATA":
                break
        fields, n = hdr["FIELDS"], int(hdr["POINTS"][0])
        if hdr["DATA"][0] != "binary":
            raise ValueError(f"only binary PCD is supported, got DATA {hdr['DATA'][0]}")
        if not (all(t == "F" for t in hdr["TYPE"]) and all(s == "4" for s in hdr["SIZE"])):
            raise ValueError("only float32 PCD fields are supported")
        arr = np.fromfile(f, dtype=np.float32, count=n * len(fields)).reshape(n, len(fields))
    return fields, arr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="input .pcd")
    ap.add_argument("dst", help="output .ply")
    a = ap.parse_args()

    fields, arr = read_pcd(a.src)
    xyz = arr[:, [fields.index(c) for c in "xyz"]].astype(np.float64)
    inten = arr[:, fields.index("intensity")] if "intensity" in fields else None
    ok = np.isfinite(xyz).all(1)
    xyz = xyz[ok]
    lo, hi = xyz.min(0), xyz.max(0)
    area = max((hi[0] - lo[0]) * (hi[1] - lo[1]), 1e-9)
    print(f"points={len(arr)} finite={ok.sum()} min={lo.round(2)} max={hi.round(2)} density={len(xyz) / area:.0f} pts/m2")

    dtype = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")] + ([("scalar_intensity", "<f4")] if inten is not None else [])
    v = np.empty(len(xyz), dtype=dtype)
    v["x"], v["y"], v["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if inten is not None:
        v["scalar_intensity"] = inten[ok]
    props = "".join(f"property {'double' if t == '<f8' else 'float'} {n}\n" for n, t in dtype)
    with open(a.dst, "wb") as f:
        f.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(v)}\n{props}end_header\n".encode())
        v.tofile(f)
    print("wrote", a.dst)


if __name__ == "__main__":
    main()
