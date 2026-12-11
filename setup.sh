#!/bin/sh
set -eu

# Use paths relative to this script, even when invoked from another directory.
cd "$(dirname "$0")"
project_dir=$(pwd)
build_failed=0

python -c 'import sys; sys.version_info >= (3, 11) or sys.exit("Full GeoPVI setup with tomo3d requires Python >= 3.11 (juliapkg==0.1.28; Python 3.12 recommended).")'

echo "Install dependencies..."
python -m pip install -r requirements.txt
echo "Dependencies installation complete"

echo "Build 2d fwi solver..."
cd geopvi/forward/fwi2d
if RESULT=$(python setup.py build_ext -i 2>&1); then
    echo "Building 2d fwi solver succeeds"
else
    echo "Error: $RESULT"
    build_failed=1
fi
cd "$project_dir"

echo "Build 2d FMM solver..."
cd geopvi/forward/tomo2d
if RESULT=$({ make && python setup.py build_ext -i; } 2>&1); then
    echo "Building 2d FMM solver succeeds"
else
    echo "Error: $RESULT"
    build_failed=1
fi
cd "$project_dir"

if [ "${1:-}" = "install" ]; then
    echo "Install GeoPVI..."
    python -m pip install -e .

    printf '\nPrepare tomo3d Julia runtime and dependencies (first setup may take several minutes)...\n'
    python -m geopvi.forward.tomo3d.install --backend process
    printf '\nGeoPVI and tomo3d installation complete.\n'
fi

if [ "$build_failed" -ne 0 ]; then
    echo "One or more 2D solver builds failed; see errors above. These builds are not required by tomo3d."
    exit 1
fi
