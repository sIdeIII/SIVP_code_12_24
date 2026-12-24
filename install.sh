#!/usr/bin/env bash
set -euo pipefail

ENV_NAME="${ENV_NAME:-RVHGS}"
ROOT="$(cd "$(dirname "$0")" && pwd)"

if ! command -v conda >/dev/null 2>&1; then
  echo "conda is required"
  exit 1
fi

# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -y -n "${ENV_NAME}" python=3.8
fi

conda activate "${ENV_NAME}"

conda install -y pytorch==2.0.1 torchvision==0.15.2 pytorch-cuda=11.8 -c pytorch -c nvidia
conda install -y -c iopath iopath
conda install -y pytorch3d -c pytorch3d

pip install -r "${ROOT}/requirement.txt"
pip install "${ROOT}/submodules/diff-gaussian-rasterization"
pip install "${ROOT}/submodules/pointnet2_ops_lib"

python - <<'PY'
import torch
import torchvision
import pytorch3d
import numpy
import cv2
import yaml
import yacs
import lpips
import tensorboard
import diff_gaussian_rasterization
import pointnet2_ops
print("python packages ok")
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("torchvision", torchvision.__version__)
print("pytorch3d", pytorch3d.__version__)
PY
