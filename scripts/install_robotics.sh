#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
  echo "Usage: $0 CONDA_PREFIX PINNED_SAM_E_CHECKOUT" >&2
  exit 2
fi
prefix=$(realpath "$1")
upstream=$(realpath "$2")
source_sim=$(realpath "${COPPELIASIM_ROOT:?Set COPPELIASIM_ROOT to your CoppeliaSim 4.1 installation}")
runtime="$prefix/share/fsail/CoppeliaSim"
if [[ ! -f "$source_sim/libcoppeliaSim.so" || ! -x "$prefix/bin/python" ]]; then
  echo "The simulator library and target Python environment are required." >&2
  exit 2
fi

# PyRep writes a Lua add-on and simulator settings while building its native module.
if [[ ! -d "$runtime" ]]; then
  mkdir -p "$(dirname "$runtime")"
  staging=$(mktemp -d "$(dirname "$runtime")/simulator.XXXXXXXX")
  trap 'if [[ -d "$staging" ]]; then rm -rf -- "$staging"; fi' EXIT
  cp -a --reflink=auto "$source_sim/." "$staging/"
  chmod -R u+rwX "$staging"
  mv -T "$staging" "$runtime"
fi
if [[ -L "$runtime/libcoppeliaSim.so.1" && ! -e "$runtime/libcoppeliaSim.so.1" ]]; then
  ln -sfn libcoppeliaSim.so "$runtime/libcoppeliaSim.so.1"
fi
export COPPELIASIM_ROOT="$runtime"
export PATH="$prefix/bin:$PATH"
export LD_LIBRARY_PATH="$runtime:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$runtime"
for project in PyRep RLBench peract_colab; do
  "$prefix/bin/python" -m pip install --no-deps --no-build-isolation -e "$upstream/samE/libs/$project"
done

yarr="$upstream/samE/libs/YARR"
printf '%s  %s\n' f57f088870bd29e7d5545c2d6a03815c40cf12a9639864eb818ed1fff314fdc7 "$yarr/requirements.txt" | sha256sum --check
build=$(mktemp -d)
trap 'rm -rf -- "$build"' EXIT
cp -r "$yarr/yarr" "$yarr/setup.py" "$yarr/LICENSE" "$build/"
sed -e 's/^opencv-python$/opencv-python-headless/' \
    -e 's/^hydra-core==1.0.5$/hydra-core==1.0.0/' \
    "$yarr/requirements.txt" > "$build/requirements.txt"
"$prefix/bin/python" -m pip install --no-deps --no-build-isolation "$build"
"$prefix/bin/python" -m pip check
