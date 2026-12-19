#!/usr/bin/env python3
"""The Windows package: a folder with everything inside (libraries, assets, configurations and
networks), which runs without any installation, and its .zip. From the repository, once the
application is built (app/PORTING.md):

  python app/package_windows.py BUILD [--crt FOLDER] [--partial] [--zip]

Writes BUILD/dist/Yolah and, with --zip, BUILD/dist/Yolah-<version>-windows.zip.
--crt: the folder of Microsoft's runtime (VC/Redist/MSVC/<version>/x64/Microsoft.VC143.CRT in
Visual Studio); by default, found through VCToolsRedistDir (the "x64 Native Tools" prompt).
--partial: without the .onnx networks that are missing (the AIs that need them are then
unavailable, or on the CPU); otherwise, a missing network is an error.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    return json.loads(re.sub(r"^\s*//.*$", "", text, flags=re.M))


def roster_files(partial):
    """The configurations of the roster and the networks they name, relative to the repository."""
    files = []

    def add(path):
        path = os.path.normpath(path)
        if path.startswith("..") or not (ROOT / path).is_file():
            sys.exit(f"missing: {path}")
        if path not in files:
            files.append(path)

    def weights(config):
        if isinstance(config.get("weights"), str):
            add(os.path.join("config", config["weights"]))

    roster = load("app/assets/ai_roster.json")
    for ai in roster["ais"] + [roster["analysis"]]:
        add("config/" + ai["config"])
        config = load("config/" + ai["config"]) | ai.get("overrides", {})
        onnx = ai.get("onnx overrides", {})
        if partial and "weights" in onnx and not (ROOT / "config" / onnx["weights"]).is_file():
            print(f"  without {onnx['weights']} ({ai['id']})")
            if config["weights"].endswith(".ts"):   # read by libtorch only
                continue
        else:
            config |= onnx
        weights(config)
        if isinstance(config.get("fallback"), str):
            add("config/" + config["fallback"])
            weights(load("config/" + config["fallback"]) | ai.get("fallback overrides", {}))
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build", type=Path)
    parser.add_argument("--crt", type=Path)
    parser.add_argument("--partial", action="store_true")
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
    files = roster_files(args.partial)

    out = args.build / "dist" / "Yolah"
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    shutil.copy2(args.build / "yolah_app.exe", out / "Yolah.exe")
    for dll in [*args.build.glob("*.dll"), *crt.glob("*.dll")]:
        shutil.copy2(dll, out)
    # The cards are the deck builder's: the application does not read them.
    shutil.copytree(ROOT / "app/assets", out / "assets", ignore=shutil.ignore_patterns("cards", ".DS_Store"))
    for path in files:
        (out / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / path, out / path)
        print(f"  {path} ({(ROOT / path).stat().st_size / 1e6:.1f} MB)")

    licenses = out / "licenses"
    licenses.mkdir()
    for source, name in [("onnxruntime-src/LICENSE", "onnxruntime.txt"),
                         ("onnxruntime-src/ThirdPartyNotices.txt", "onnxruntime-third-party.txt"),
                         ("sdl3-src/LICENSE.txt", "SDL3.txt")]:
        shutil.copy2(args.build / "_deps" / source, licenses / name)

    version = re.search(r'APP_VERSION = "(.*?)"', (ROOT / "app/yolah_app.cpp").read_text(encoding="utf-8")).group(1)
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    # Its presence tells the application that it is packaged (init_paths).
    (out / "BUILD_ID").write_text(f"{version} {commit} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")

    content = [p for p in out.rglob("*") if p.is_file()]
    print(f"{out}: {len(content)} files, {sum(p.stat().st_size for p in content) / 1e6:.0f} MB")
    if args.zip:
        archive = out.parent / f"Yolah-{version}-windows.zip"
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
            for p in content:
                z.write(p, Path("Yolah") / p.relative_to(out))
        print(f"{archive}: {archive.stat().st_size / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
