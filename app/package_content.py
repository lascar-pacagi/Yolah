"""What the Windows and Linux packages have in common: the assets, the configurations of the roster
and their networks, the licenses, BUILD_ID (app/package_windows.py, app/package_linux.py)."""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    return json.loads(re.sub(r"^\s*//.*$", "", text, flags=re.M))


def roster_files():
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
        # Both networks of the ResNet: the .bin for the processor, the .onnx for a GPU.
        weights(ai.get("onnx overrides", {}))
        if str(config.get("weights", "")).endswith(".ts"):   # read by libtorch only
            continue
        table = os.path.normpath(os.path.join("config", str(config.get("weights"))))
        if ai.get("baby only") and not (ROOT / table).is_file():   # its table, while it is not there yet
            print(f"without {table}: {ai['name']} will not be offered", file=sys.stderr)
        else:
            weights(config)
        if isinstance(config.get("fallback"), str):
            add("config/" + config["fallback"])
            weights(load("config/" + config["fallback"]) | ai.get("fallback overrides", {}))
    return files


def version():
    return re.search(r'APP_VERSION = "(.*?)"', (ROOT / "app/yolah_app.cpp").read_text(encoding="utf-8")).group(1)


def copy_content(out, build, system):
    """Into out, the folder of the executable; system: linux or windows."""
    files = roster_files()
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
                         ("webgpu-src/onnxruntime_ep_webgpu-0.6.0.dist-info/licenses/ThirdPartyNotices.txt", "onnxruntime-webgpu-third-party.txt"),
                         ("sdl3-src/LICENSE.txt", "SDL3.txt")]:
        shutil.copy2(build / "_deps" / source, licenses / name)
    # The libraries compiled into the application, and those of this system's package.
    for folder in ["all", system]:
        shutil.copytree(ROOT / "app/packaging/licenses" / folder, licenses, dirs_exist_ok=True)
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    # Its presence tells the application that it is packaged (init_paths).
    (out / "BUILD_ID").write_text(f"{version()} {commit} {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
