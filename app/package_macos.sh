#!/bin/bash
# Yolah.app and its .dmg: a self-contained application (libraries, assets, configurations and
# networks inside). From the repository, once the .onnx networks exist (app/PORTING.md):
#
#   app/package_macos.sh [build folder, app/build-macos by default]        JOBS: processors used
#
# Writes dist/Yolah.app and dist/Yolah-<version>.dmg in the build folder. The signature is ad hoc:
# on another Mac, a downloaded .dmg is refused until the user allows it (System Settings, Privacy
# & Security); to avoid this, an Apple Developer identity and a notarization are needed.
set -euo pipefail
cd "$(dirname "$0")/.."
BUILD=${1:-app/build-macos}
JOBS=${JOBS:-$(sysctl -n hw.ncpu)}
export MACOSX_DEPLOYMENT_TARGET=14.0   # that of ONNX Runtime's binary
DIST=$BUILD/dist
APP=$DIST/Yolah.app
RES=$APP/Contents/Resources
LIBS=$APP/Contents/Frameworks
EXE=$APP/Contents/MacOS/yolah_app
VERSION=$(sed -n 's/.*APP_VERSION = "\(.*\)".*/\1/p' app/yolah_app.cpp)

# OpenMP: conda-forge's LLVM library, for macOS 11 or later (Homebrew's is for the macOS of this Mac).
OMP=$BUILD/libomp
if [ ! -e "$OMP/lib/libomp.dylib" ]; then
    mkdir -p "$OMP"
    name=llvm-openmp-23.1.7-ha11b98b_0
    curl -fsSL --retry 3 -o "$OMP/omp.conda" "https://conda.anaconda.org/conda-forge/osx-arm64/$name.conda"
    echo "dab8d391ac3e5f1fcc4ed03fa6a15a44063a578a0fc8f6c8b914a506e987239b  $OMP/omp.conda" | shasum -a 256 -c -
    (cd "$OMP" && cmake -E tar xf omp.conda && cmake -E tar xf "pkg-$name.tar.zst" && cmake -E tar xf "info-$name.tar.zst")
fi

cmake -S app -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DYOLAH_APP_TORCH=OFF -DYOLAH_FETCH_SDL3=ON \
    -DOpenMP_ROOT="$(cd "$OMP" && pwd)"
cmake --build "$BUILD" -j "$JOBS"

rm -rf "$APP"
mkdir -p "$RES/assets" "$LIBS" "$(dirname "$EXE")"
cp "$BUILD/yolah_app" "$EXE"

# ── the libraries: every one that is not the system's, found through the executable's rpaths ──
rpaths=$(otool -l "$EXE" | awk '/LC_RPATH/ {r=1} r && $1 == "path" {print $2; r=0}')
bundle_libs() {   # the libraries of $1, copied, and their references rewritten
    local lib name src r
    for lib in $(otool -L "$1" | awk 'NR > 1 {print $1}'); do
        name=$(basename "$lib")
        case $lib in /usr/lib/*|/System/*) continue ;; esac
        if [ "$name" = "$(basename "$1")" ]; then continue; fi
        if [ ! -e "$LIBS/$name" ]; then
            src=$lib
            if [[ $lib == @* ]]; then
                src=
                for r in $rpaths; do if [ -e "$r/$name" ]; then src=$r/$name; break; fi; done
            fi
            if [ ! -e "$src" ]; then echo "library not found: $lib" >&2; exit 1; fi
            cp -L "$src" "$LIBS/$name"
            chmod u+w "$LIBS/$name"
            install_name_tool -id "@rpath/$name" "$LIBS/$name"
            bundle_libs "$LIBS/$name"
        fi
        install_name_tool -change "$lib" "@rpath/$name" "$1"
    done
}
bundle_libs "$EXE"
for r in $rpaths; do install_name_tool -delete_rpath "$r" "$EXE"; done
install_name_tool -add_rpath @executable_path/../Frameworks "$EXE"

# ── the data (the cards are the deck builder's: the application does not read them) ──
rsync -a --exclude cards --exclude .DS_Store app/assets/ "$RES/assets/"
/usr/bin/python3 - "$RES" <<'PY'
# The configurations of the roster and the networks they name.
import json, os, re, shutil, sys
res = sys.argv[1]
def load(path):
    text = open(path, encoding="utf-8").read()
    return json.loads(re.sub(r"^\s*//.*$", "", text, flags=re.M))
def add(path):   # relative to the repository
    path = os.path.normpath(path)
    if path.startswith("..") or not os.path.isfile(path):
        sys.exit("missing: " + path)
    dst = os.path.join(res, path)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy2(path, dst)
        print(f"  {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
def weights(config):
    if isinstance(config.get("weights"), str):
        add(os.path.join("config", config["weights"]))
roster = load("app/assets/ai_roster.json")
for ai in roster["ais"] + [roster["analysis"]]:
    add("config/" + ai["config"])
    config = load("config/" + ai["config"]) | ai.get("overrides", {}) | ai.get("onnx overrides", {})
    weights(config)
    if isinstance(config.get("fallback"), str):
        add("config/" + config["fallback"])
        weights(load("config/" + config["fallback"]) | ai.get("fallback overrides", {}))
PY
mkdir "$RES/licenses"
cp "$BUILD/_deps/onnxruntime-src/LICENSE" "$RES/licenses/onnxruntime.txt"
cp "$BUILD/_deps/onnxruntime-src/ThirdPartyNotices.txt" "$RES/licenses/onnxruntime-third-party.txt"
cp "$BUILD/_deps/sdl3-src/LICENSE.txt" "$RES/licenses/SDL3.txt"
cp "$OMP/info/licenses/openmp/LICENSE.TXT" "$RES/licenses/libomp.txt"
cp app/packaging/licenses/all/*.txt "$RES/licenses/"
echo "$VERSION $(git rev-parse --short HEAD) $(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$RES/BUILD_ID"

# ── the icon and the description ──
ICONS=$(mktemp -d)/yolah.iconset
mkdir "$ICONS"
for s in 16 32 128 256 512; do
    sips -z $s $s app/packaging/icon.png --out "$ICONS/icon_${s}x$s.png" >/dev/null
    sips -z $((2 * s)) $((2 * s)) app/packaging/icon.png --out "$ICONS/icon_${s}x$s@2x.png" >/dev/null
done
iconutil -c icns "$ICONS" -o "$RES/yolah.icns"
rm -r "$(dirname "$ICONS")"
# The oldest macOS that every binary accepts.
MINOS=$(for f in "$EXE" "$LIBS"/*; do otool -l "$f" | awk '$1 == "minos" {print $2}'; done | sort -V | tail -1)
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>Yolah</string>
<key>CFBundleDisplayName</key><string>Yolah</string>
<key>CFBundleIdentifier</key><string>fr.yolah.app</string>
<key>CFBundleExecutable</key><string>yolah_app</string>
<key>CFBundleIconFile</key><string>yolah</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleShortVersionString</key><string>$VERSION</string>
<key>CFBundleVersion</key><string>$VERSION</string>
<key>LSMinimumSystemVersion</key><string>$MINOS</string>
<key>LSApplicationCategoryType</key><string>public.app-category.board-games</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
plutil -lint -s "$APP/Contents/Info.plist"

# ── the signature (the libraries first), then the disk image ──
codesign --force --sign - "$LIBS"/*.dylib
codesign --force --sign - "$APP"
codesign --verify --deep --strict "$APP"

DMG=$DIST/Yolah-$VERSION.dmg
STAGE=$(mktemp -d)
cp -Rc "$APP" "$STAGE/"
ln -s /Applications "$STAGE/Applications"
rm -f "$DMG"
for try in 1 2 3; do   # "Resource busy", now and then
    if hdiutil create -quiet -ov -volname Yolah -srcfolder "$STAGE" -format ULFO "$DMG"; then break; fi
    if [ $try = 3 ]; then exit 1; fi
    sleep 5
done
rm -r "$STAGE"
du -sh "$APP" "$DMG"
