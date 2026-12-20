#!/bin/bash
# The AppImage, built in a container (podman or docker). From the repository:
#
#   app/package_linux.sh        JOBS=2: the number of processors used
#
# Writes app/build-linux/dist/Yolah-<version>-x86_64.AppImage.
set -euo pipefail
cd "$(dirname "$0")/.."
ENGINE=${ENGINE:-$(command -v podman || command -v docker)}
"$ENGINE" build -t yolah-linux -f app/packaging/linux.Containerfile app/packaging
"$ENGINE" run --rm --cpus "${JOBS:-2}" -v "$PWD:/yolah" -w /yolah -e JOBS="${JOBS:-2}" yolah-linux bash -euc '
    git config --global --add safe.directory /yolah
    cmake -S app -B app/build-linux -G Ninja -Wno-dev -DCMAKE_BUILD_TYPE=Release \
        -DYOLAH_APP_TORCH=OFF -DYOLAH_PORTABLE=ON -DYOLAH_FETCH_SDL3=ON -DYOLAH_OPENVINO=ON
    cmake --build app/build-linux -j "$JOBS"
    python3.11 -B app/package_linux.py app/build-linux --appimagetool /opt/appimagetool --runtime /opt/runtime --jobs "$JOBS"
'
