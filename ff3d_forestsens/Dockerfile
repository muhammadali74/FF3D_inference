# syntax=docker/dockerfile:1
# =============================================================================
# ForestFormer3D (FF3D) inference image — CUDA 12.8 / PyTorch 2.7.1
#
# GPUs:   compute capability 7.5 – 12.0 (Turing, Ampere incl. A100, Ada,
#         Hopper, Blackwell incl. RTX 50-series), plus PTX for newer.
# Host:   Linux + NVIDIA driver >= 570 + NVIDIA Container Toolkit.
# Build:  cd ff3d_forestsens && docker build -t ff3d:cu128 .
#         Optional build args:
#           UBUNTU_MIRROR  apt mirror if archive.ubuntu.com is slow/blocked,
#                          e.g. https://mirrors.edge.kernel.org/ubuntu
#           MAX_JOBS       parallel compile jobs (default 8)
#
# Every version below is pinned (base image by digest, Python packages by
# exact version, git sources by commit) so a rebuild produces the same image.
# =============================================================================
ARG BASE_IMAGE=nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04@sha256:ad6d59a3bbf3e82c1c849c9ac09cfc2a3e0bbb8655042fd899be6681b3fe2a85
FROM ${BASE_IMAGE}

ARG UBUNTU_MIRROR=http://archive.ubuntu.com/ubuntu
ARG MAX_JOBS=8

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    CUDA_HOME=/usr/local/cuda \
    PATH=/usr/local/cuda/bin:$PATH \
    TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX" \
    FORCE_CUDA=1 \
    MAX_JOBS=${MAX_JOBS}

# -----------------------------------------------------------------------------
# 1. System packages (Python 3.10 is Ubuntu 22.04's system Python)
# -----------------------------------------------------------------------------
RUN sed -i "s#http://archive.ubuntu.com/ubuntu#${UBUNTU_MIRROR}#g; s#http://security.ubuntu.com/ubuntu#${UBUNTU_MIRROR}#g" /etc/apt/sources.list \
    && printf 'Acquire::Retries "10";\nAcquire::http::Timeout "120";\nAcquire::https::Timeout "120";\n' > /etc/apt/apt.conf.d/80-retries \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 python3-dev python3-pip python-is-python3 \
        git build-essential cmake ninja-build pkg-config \
        libopenblas-dev libsparsehash-dev \
        libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 libgomp1 \
        libgeos-dev rsync ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------------------------------------------------------
# 2. Pip tooling + global constraints.
#    setuptools<70 keeps pkg_resources / `setup.py install` working for the
#    old extension builds (MinkowskiEngine, mmcv). PIP_CONSTRAINT also applies
#    inside pip's build environments, and pins numpy/torch so no later
#    install can silently swap them.
# -----------------------------------------------------------------------------
COPY docker/pip-constraints.txt /etc/pip-constraints.txt
ENV PIP_CONSTRAINT=/etc/pip-constraints.txt
RUN python -m pip install --upgrade pip==24.2 setuptools==69.5.1 wheel==0.43.0

# -----------------------------------------------------------------------------
# 3. PyTorch 2.7.1 + CUDA 12.8 (first release with RTX 50-series kernels)
# -----------------------------------------------------------------------------
RUN pip install torch==2.7.1+cu128 torchvision==0.22.1+cu128 \
        --index-url https://download.pytorch.org/whl/cu128 \
        --extra-index-url https://pypi.org/simple \
    && pip install numpy==1.24.4

# -----------------------------------------------------------------------------
# 4. Prebuilt CUDA wheels, verified on an RTX 5090 (sm_120):
#    torch-scatter / torch-cluster from PyG (exact torch-2.7 + cu128 builds —
#    an unpinned torch-cluster is what returned garbage FPS indices before),
#    spconv + cumm for CUDA 12.6 (runs on CUDA 12.8 drivers).
# -----------------------------------------------------------------------------
RUN pip install --only-binary=:all: \
        torch-scatter==2.1.2+pt27cu128 torch-cluster==1.6.3+pt27cu128 \
        -f https://data.pyg.org/whl/torch-2.7.0+cu128.html \
    && pip install --only-binary=:all: spconv-cu126==2.3.8 cumm-cu126==0.7.11

# -----------------------------------------------------------------------------
# 5. Python dependencies of FF3D / OpenMMLab (pure Python or prebuilt wheels)
# -----------------------------------------------------------------------------
RUN pip install \
        mmengine==0.7.3 mmdet==3.0.0 mmsegmentation==1.0.0 \
        addict==2.4.0 yapf==0.33.0 termcolor==2.3.0 rich==13.3.5 \
        opencv-python==4.7.0.72 pycocotools==2.0.6 Shapely==1.8.5 \
        scipy==1.10.1 terminaltables==3.1.10 numba==0.57.0 llvmlite==0.40.0 \
        pandas==2.0.1 matplotlib==3.5.2 scikit-learn==1.2.2 \
        pyquaternion==0.9.9 descartes==1.1.0 cachetools==5.3.0 fire==0.5.0 \
        trimesh==3.21.6 open3d==0.17.0 plyfile==1.0.2 \
        "laspy[lazrs]==2.5.4" tqdm==4.66.5 joblib==1.2.0 \
        tensorboard==2.15.1 pybind11==2.10.4 ninja==1.11.1 \
    && pip install --no-deps nuscenes-devkit==1.1.10 lyft-dataset-sdk==0.0.8
#    nuscenes/lyft: imported by mmdet3d's metrics modules only; --no-deps
#    skips their Jupyter/notebook dependency chain.

# -----------------------------------------------------------------------------
# 6. mmcv 2.0.1 with CUDA ops, built from source.
#    mmdet 3.0.0 asserts mmcv<2.1.0; no prebuilt 2.0.x wheel exists for
#    torch 2.7, and torch 2.x headers need C++17.
# -----------------------------------------------------------------------------
RUN git clone --depth 1 -b v2.0.1 https://github.com/open-mmlab/mmcv.git /opt/mmcv \
    && cd /opt/mmcv \
    && sed -i "s/'-std=c++14'/'-std=c++17'/g" setup.py \
    && MMCV_WITH_OPS=1 pip install --no-deps --no-build-isolation -v . \
    && cd / && rm -rf /opt/mmcv

# -----------------------------------------------------------------------------
# 7. mmdetection3d at the commit FF3D was developed against
# -----------------------------------------------------------------------------
RUN pip install --no-deps --no-build-isolation \
        "git+https://github.com/open-mmlab/mmdetection3d.git@22aaa47fdb53ce1870ff92cb7e3f96ae38d17f61"

# -----------------------------------------------------------------------------
# 8. MinkowskiEngine 0.5.4 — community branch with CUDA 12 build fixes
#    (upstream NVIDIA/MinkowskiEngine does not compile against CUDA 12).
#    docker/minkowskiengine-cuda128.patch: CUDA 12.8's libcu++ makes a
#    unique_ptr -> shared_ptr assignment ambiguous (std:: vs cuda::std::
#    __to_address); the patch builds the shared_ptr from pointer + deleter.
#    --force_cuda: no GPU is visible during `docker build`.
# -----------------------------------------------------------------------------
COPY docker/minkowskiengine-cuda128.patch /tmp/me.patch
RUN git clone https://github.com/CiSong10/MinkowskiEngine.git /opt/MinkowskiEngine \
    && cd /opt/MinkowskiEngine \
    && git checkout 829bf19859c650776f9466dd2b14b44a91eb1fa9 \
    && git apply /tmp/me.patch \
    && python setup.py install --force_cuda --blas=openblas \
    && cd / && rm -rf /opt/MinkowskiEngine

# -----------------------------------------------------------------------------
# 9. torch-points-kernels 0.7.0 (source build against this torch)
# -----------------------------------------------------------------------------
RUN pip install --no-deps --no-build-isolation torch-points-kernels==0.7.0

# -----------------------------------------------------------------------------
# 10. segmentator (ScanNet superpoints), built in /opt — NOT /workspace —
#     so bind-mounting the repo over /workspace cannot hide it.
#     Its main.py imports `.csrc.build.libsegmentator`, so the build dir stays.
# -----------------------------------------------------------------------------
RUN git clone https://github.com/Karbo123/segmentator.git /opt/segmentator \
    && cd /opt/segmentator \
    && git checkout 76efe46d03dd27afa78df972b17d07f2c6cfb696 \
    && sed -i 's/set(CMAKE_CXX_STANDARD 14)/set(CMAKE_CXX_STANDARD 17)/' csrc/CMakeLists.txt \
    && mkdir -p csrc/build && cd csrc/build \
    && cmake .. \
        -DCMAKE_PREFIX_PATH="$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')" \
        -DPYTHON_INCLUDE_DIR="$(python -c "import sysconfig; print(sysconfig.get_paths()['include'])")" \
        -DPYTHON_LIBRARY="$(python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR') + '/libpython3.10.so')")" \
    && make -j"${MAX_JOBS}" \
    && touch /opt/segmentator/csrc/__init__.py /opt/segmentator/csrc/build/__init__.py

# -----------------------------------------------------------------------------
# 11. FF3D's patched mmengine / mmdet3d files, applied at build time
#     (previously copied in on every container start).
# -----------------------------------------------------------------------------
COPY replace_mmdetection_files/ /tmp/replace/
RUN SP=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])") \
    && cp /tmp/replace/loops.py         "$SP/mmengine/runner/loops.py" \
    && cp /tmp/replace/base_model.py    "$SP/mmengine/model/base_model/base_model.py" \
    && cp /tmp/replace/transforms_3d.py "$SP/mmdet3d/datasets/transforms/transforms_3d.py" \
    && rm -rf /tmp/replace

# -----------------------------------------------------------------------------
# 12. Runtime environment
#     TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD: torch>=2.6 defaults torch.load to
#     weights_only=True, which rejects FF3D's mmengine checkpoint.
# -----------------------------------------------------------------------------
ENV PYTHONPATH=/workspace:/workspace/oneformer3d:/opt \
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 \
    OMP_NUM_THREADS=16

# Import check: fails the build if any module or compiled extension is broken.
RUN cd /tmp && python -c "\
import torch, torchvision, numpy, mmengine, mmcv, mmdet, mmdet3d, mmseg; \
from mmcv.ops import ball_query; \
import MinkowskiEngine, spconv.pytorch, torch_scatter, torch_cluster, torch_points_kernels, segmentator; \
import plyfile, laspy, open3d, scipy, sklearn, numba, cv2, shapely; \
print('torch', torch.__version__, '| mmcv', mmcv.__version__, '| mmdet3d', mmdet3d.__version__, '| ME', MinkowskiEngine.__version__, '| numpy', numpy.__version__)"

# -----------------------------------------------------------------------------
# 13. Project code (run_docker_locally.sh bind-mounts the repo over this)
# -----------------------------------------------------------------------------
WORKDIR /workspace
COPY . /workspace
RUN chmod +x /workspace/entrypoint_ff3d.sh /workspace/run_oracle_pipeline.sh

ENTRYPOINT ["bash", "-lc", "set -euo pipefail; bash /workspace/entrypoint_ff3d.sh"]
