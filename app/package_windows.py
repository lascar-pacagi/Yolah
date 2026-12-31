#!/usr/bin/env python3
"""The Windows package: a folder with everything inside (libraries, assets, configurations and
networks), which runs without any installation, and its .zip. From the repository, once the
application is built (app/PORTING.md):

  python app/package_windows.py BUILD [--crt FOLDER] [--zip]

Writes BUILD/dist/Yolah and, with --zip, BUILD/dist/Yolah-<version>-windows.zip.
--crt: the folder of Microsoft's runtime (VC/Redist/MSVC/<version>/x64/Microsoft.VC143.CRT in
Visual Studio); by default, found through VCToolsRedistDir (the "x64 Native Tools" prompt).
"""
import argparse
import os
import shutil
import sys
import zipfile
from pathlib import Path

from package_content import copy_content, version


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build", type=Path)
    parser.add_argument("--crt", type=Path)
    parser.add_argument("--zip", action="store_true")
    args = parser.parse_args()

    crt = args.crt
    if crt is None:
        redist = os.environ.get("VCToolsRedistDir")
        crt = next(iter(sorted(Path(redist, "x64").glob("Microsoft.VC*.CRT"))), None) if redist else None
    if crt is None or not (crt / "vcruntime140.dll").is_file():
        sys.exit("Microsoft's runtime not found: give its folder with --crt")
    if not (args.build / "yolah_app.exe").is_file():
        sys.exit(f"not built: {args.build / 'yolah_app.exe'}")

    out = args.build / "dist" / "Yolah"
    if out.exists():
        for dll in out.glob("*.dll"):   # Microsoft's are read-only: Windows would refuse to delete them
            dll.chmod(0o666)
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy2(args.build / "yolah_app.exe", out / "Yolah.exe")
    for dll in [*args.build.glob("*.dll"), *crt.glob("*.dll")]:
        shutil.copy2(dll, out)
    shutil.copytree(args.build / "D3D12", out / "D3D12")   # Microsoft's Direct3D 12, for WebGPU
    copy_content(out, args.build, "windows")

    content = [p for p in out.rglob("*") if p.is_file()]
    print(f"{out}: {len(content)} files, {sum(p.stat().st_size for p in content) / 1e6:.0f} MB")
    if args.zip:
        archive = out.parent / f"Yolah-{version()}-windows.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in content:
                z.write(p, Path("Yolah") / p.relative_to(out))
        print(f"{archive}: {archive.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
