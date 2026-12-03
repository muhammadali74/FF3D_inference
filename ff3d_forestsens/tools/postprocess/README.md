# FF3D post-processing tools

Helpers for running ForestFormer3D on dense GLIM maps and getting labels back onto
the original points, in the input's coordinate frame. The python scripts need
`numpy`, `scipy` and `plyfile`; all are in the FF3D image, so `run_thinned.sh`
runs them inside it and the host needs nothing extra.

| Script | What it does |
|---|---|
| `run_thinned.sh` | End to end: thin → FF3D (`run_docker_locally.sh`) → labels back onto every input point, optionally also labelling the uncleaned map. |
| `thin.py` | Keeps one **original** point per voxel (no averaging, coordinates untouched). |
| `propagate_labels.py` | Copies `semantic_pred` / `instance_pred` / `score` from the FF3D output to every original point by nearest neighbour; keeps all original fields. |
| `pcd_to_ply.py` | Binary float32 PCD (e.g. GLIM `map.pcd`) → PLY with float64 x/y/z and `scalar_intensity`. |
| `label_raw_map.py` | Crops an uncleaned map to the cleaning step's circle (`crop_polygon.json`) and labels it from the segmented cleaned map; adds `nn_dist`. |

## Why thin first

FF3D maps every input point to its nearest voxel with `torch.cdist`, whose cost grows
with *input points × voxels*, so very dense clouds are slow. The network itself only
sees a 0.2 m voxel grid, so thinning to a few centimetres first removes points it never
uses as separate inputs. Every original point is labelled afterwards from its nearest
thinned point (at 3 cm that is at most ~4.5 cm away). Use `VOXEL=0` to run at full resolution.

## Usage

Run from anywhere; paths are resolved relative to this repo. Needs docker access
(docker group, or `sudo`).

```bash
# Cleaned map, 3 cm thinning, GPU 0
tools/postprocess/run_thinned.sh /data/scan/map_clean.ply /data/results/scan scan

# ...and also label the uncleaned map inside the cleaning crop
RAW_PCD=/data/scan/map.pcd CROP_JSON=/data/scan/crop_polygon.json \
  tools/postprocess/run_thinned.sh /data/scan/map_clean.ply /data/results/scan scan

# Full resolution, on GPU 1, with a specific image
VOXEL=0 GPU_ID=1 IMAGE_NAME=migrated/forestformer:fixed \
  tools/postprocess/run_thinned.sh /data/scan/map_clean.ply /data/results/scan scan
```

Outputs in the results folder:

| File | Contents |
|---|---|
| `<name>_ff3d.ply` | Every input point with its original fields plus `semantic_pred` (0 ground, 1 wood, 2 leaf), `instance_pred` (tree ID, −1 = none) and `score`. |
| `<name>_raw_ff3d.ply` | Only with `RAW_PCD`: uncleaned points inside the crop circle, same labels plus `nn_dist` (m). |
| `<name>_results.zip`, `<name>/` | Raw FF3D output. |
| `log_<name>.txt` | FF3D log. |

The printed checks are worth a glance: input and output bounds should match, and for a
full-resolution run `exact matches` should be 100 %.

## Two GPUs at once

A run writes intermediate data inside the repo (`ff3d_forestsens/data/ForAINetV2`) and
uses the repo's `FF3D_oracle/bucket_*` folders, so parallel runs need **separate copies
of the repo**, one per GPU:

```bash
cp -a FF3D_inference FF3D_inference_gpu1
FF3D_inference/ff3d_forestsens/tools/postprocess/run_thinned.sh      a.ply out/a a &   # GPU 0
GPU_ID=1 FF3D_inference_gpu1/ff3d_forestsens/tools/postprocess/run_thinned.sh b.ply out/b b &
wait
```

`run_thinned.sh` gives each GPU its own container name (`ff3d-gpu<N>`) and ssh port
(`49220+N`), so the two containers don't collide.

## Labelling the uncleaned map

Cleaning removes real foliage as well as noise, so `label_raw_map.py` labels the
uncleaned `map.pcd` too. Points that cleaning removed take the label of the nearest
cleaned point; points far from any cleaned point (isolated outliers) get a label that
is only a guess. Filter on `nn_dist`, e.g. keep `nn_dist < 0.1`. In practice ~93–97 %
of points inside the crop are within 10 cm of a labelled point.
