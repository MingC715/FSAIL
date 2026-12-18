#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 ]]; then
  echo "Usage: $0 NEW_CONDA_PREFIX PINNED_SAM_E_CHECKOUT" >&2
  exit 2
fi
: "${COPPELIASIM_ROOT:?Set COPPELIASIM_ROOT to a CoppeliaSim 4.1 installation}"
if [[ ! -f "$COPPELIASIM_ROOT/libcoppeliaSim.so" ]]; then
  echo "CoppeliaSim library missing under COPPELIASIM_ROOT: $COPPELIASIM_ROOT" >&2
  exit 2
fi
release=$(cd "$(dirname "$0")/.." && pwd)
prefix=$(realpath -m "$1")
upstream=$(realpath "$2")
if [[ -e "$prefix" ]]; then echo "Choose a new environment path: $prefix" >&2; exit 2; fi
python3 "$release/scripts/check_runtime_sources.py" "$upstream/samE/libs"
build_dir=$(mktemp -d)
trap 'rm -rf -- "$build_dir"' EXIT
pytorch3d=pytorch3d-0.7.7-py38_cu117_pyt201.tar.bz2
pkg=${FSAIL_PYTORCH3D_PACKAGE:-"$build_dir/$pytorch3d"}
if [[ -z "${FSAIL_PYTORCH3D_PACKAGE:-}" ]]; then
  curl --fail --location --retry 2 --output "$pkg" \
    "https://conda.anaconda.org/pytorch3d/linux-64/$pytorch3d"
fi
pkg=$(realpath "$pkg")
printf '%s  %s\n' b8d2fb14dbe5454878e54fd05127ff4dbe8f0492cbd13f0cf83830ffad3e7bc5 "$pkg" | sha256sum --check
conda create -y --override-channels -c "${FSAIL_CONDA_CHANNEL:-https://repo.anaconda.com/pkgs/main}" -p "$prefix" python=3.8.13 pip=24.0 setuptools=69.5.1 wheel=0.43.0
export PATH="$prefix/bin:$PATH"
py="$prefix/bin/python"
"$py" -m pip install --index-url https://download.pytorch.org/whl/cu117 torch==2.0.1+cu117 torchvision==0.15.2+cu117 torchaudio==2.0.2+cu117
"$py" -m pip install -r "$release/requirements.txt"
conda install -y --offline --no-deps -p "$prefix" "$pkg"
cp -R "$release/third_party/CLIP" "$build_dir/CLIP"
cp "$upstream/samE/libs/peract/helpers/clip/core/bpe_simple_vocab_16e6.txt.gz" "$build_dir/CLIP/clip/"
"$py" -m pip install --no-deps --no-build-isolation "$build_dir/CLIP"
bash "$release/scripts/install_robotics.sh" "$prefix" "$upstream"
echo "Activate the environment with conda activate $prefix"
