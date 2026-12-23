#!/usr/bin/env python3
"""The Linux package: Yolah-<version>-x86_64.AppImage, a single file to make executable and run, with
everything inside (libraries, assets, configurations and networks). From the repository, once the
application is built:

  python3 app/package_linux.py BUILD --appimagetool FILE --runtime FILE

A binary runs on the systems whose glibc is at least as recent as that of the system that built it:
app/package_linux.sh builds in a container of AlmaLinux 9 (glibc 2.34).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from package_content import ROOT, copy_content, version

# Found on every system, and to be taken from it. The others go into the package.
SYSTEM = re.compile(r"(ld-linux-x86-64|libc|libm|libmvec|libdl|librt|libpthread|libgcc_s|libstdc\+\+)\.so")

DESKTOP = """[Desktop Entry]
Type=Application
Name=Yolah
Exec=Yolah
Icon=yolah
Categories=Game;BoardGame;
"""


def libraries(binary):
    """The libraries of binary that are not the system's: name -> path."""
    found = {}
    for line in subprocess.run(["ldd", binary], capture_output=True, text=True, check=True).stdout.splitlines():
        if "not found" in line:
            sys.exit(f"library not found: {line.strip()}")
        if (m := re.match(r"\s*(\S+) => (\S+)", line)) and not SYSTEM.match(m[1]):
            found[m[1]] = m[2]
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build", type=Path)
    parser.add_argument("--appimagetool", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2, help="threads of the compression")
    args = parser.parse_args()

    app = args.build / "dist" / "Yolah.AppDir"
    if app.exists():
        shutil.rmtree(app)
    out = app / "yolah"
    out.mkdir(parents=True)
    exe = out / "Yolah"
    shutil.copy2(args.build / "yolah_app", exe)
    for name, path in libraries(exe).items():
        shutil.copy2(path, out / name)
        subprocess.run(["patchelf", "--set-rpath", "$ORIGIN", out / name], check=True)
        print(f"  {name}")
    subprocess.run(["patchelf", "--set-rpath", "$ORIGIN", exe], check=True)
    subprocess.run(["strip", exe], check=True)
    shutil.copy2(args.build / "libonnxruntime_providers_webgpu.so", out)   # loaded at run time
    if (args.build / "openvino").is_dir():   # Intel's GPUs and NPUs (app/openvino.cmake)
        shutil.copytree(args.build / "openvino", out / "openvino")
    copy_content(out, args.build, "linux")

    (app / "AppRun").symlink_to("yolah/Yolah")
    (app / "yolah.desktop").write_text(DESKTOP)
    shutil.copy2(ROOT / "app/packaging/icon.png", app / "yolah.png")
    image = app.parent / f"Yolah-{version()}-x86_64.AppImage"
    subprocess.run([args.appimagetool, "--appimage-extract-and-run", "--no-appstream",
                    "--mksquashfs-opt", "-processors", "--mksquashfs-opt", str(args.jobs),
                    "--runtime-file", args.runtime, app, image],
                   check=True, env=os.environ | {"ARCH": "x86_64"})
    print(f"{image}: {image.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
