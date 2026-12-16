#!/usr/bin/env python3
"""Download the viewer's textures, models and lighting into assets/.

Everything comes from Poly Haven (https://polyhaven.com) under CC0.
Files that are already present are skipped. Standard library only.
"""
import json
import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent / "assets"
API = "https://api.polyhaven.com/files/"

# name: resolution
TEXTURES = {
    "concrete_floor_worn_001": "2k",
    "interior_tiles": "2k",
    "dirty_carpet": "2k",
    "corrugated_iron_02": "1k",
    "painted_plaster_wall": "1k",
    "painted_metal_shutter": "1k",
    "plywood": "1k",
    "wood_planks_grey": "1k",
    "metal_plate_02": "1k",
}
MODELS = [
    "Barrel_01", "barrel_03", "cardboard_box_01", "hand_truck",
    "industrial_pastic_container", "korean_fire_extinguisher_01",
    "ladder_sectioned_01", "metal_tool_chest", "plastic_crate_03", "power_box_01",
    "security_camera_01", "tool_cart", "WetFloorSign_01", "wooden_crate_01",
]
HDRIS = {"empty_warehouse_01": "2k"}
# The person of the film clips: "Man" by Quaternius, CC0 1.0 (https://poly.pizza/m/HMnuH5geEG).
PERSON = (
    "https://static.poly.pizza/3746be88-6799-4817-929b-6bc067c47caa.glb",
    "models/person/Man.glb",
)
# Poly Haven name -> our file name
MAPS = {"Diffuse": "color", "nor_gl": "normal", "arm": "arm"}


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "generic-client"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def save(url, path):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    data = get(url)
    path.write_bytes(data)
    print(f"{len(data) / 1e6:6.2f} MB  {path.relative_to(ROOT.parent)}")


def files(name):
    return json.loads(get(API + name))


def main():
    save(PERSON[0], ROOT / PERSON[1])
    for name, size in TEXTURES.items():
        listing = files(name)
        for theirs, ours in MAPS.items():
            save(listing[theirs][size]["jpg"]["url"], ROOT / "textures" / name / f"{ours}.jpg")
    for name in MODELS:
        entry = files(name)["gltf"]["1k"]["gltf"]
        folder = (ROOT / "models" / name).resolve()
        save(entry["url"], folder / f"{name}.gltf")
        for relative, part in entry["include"].items():
            path = (folder / relative).resolve()
            if not path.is_relative_to(folder):
                raise SystemExit(f"unexpected path in {name}: {relative}")
            save(part["url"], path)
    for name, size in HDRIS.items():
        save(files(name)["hdri"][size]["hdr"]["url"], ROOT / "hdri" / f"{name}.hdr")


if __name__ == "__main__":
    main()
