import json

import numpy as np
from PIL import Image

from src.blocks import crop_blocks


def synthetic(path, ink=0):
    pixels = np.full((300, 400), 255, dtype=np.uint8)
    for y in [10, 150, 290]:
        pixels[y:y + 3] = 0
    pixels[60:70, 50:120] = ink
    Image.fromarray(pixels).save(path)


def test_crop_cache_rebuilds_when_source_changes(tmp_path):
    source = tmp_path / "source.png"
    cache = tmp_path / "cache"
    synthetic(source)
    crops = crop_blocks(source, cache)
    manifest = cache / "source/manifest.json"
    old = json.loads(manifest.read_text())
    first_pixels = crops[0].read_bytes()
    synthetic(source, ink=40)
    crops = crop_blocks(source, cache)
    new = json.loads(manifest.read_text())
    assert old["image_sha256"] != new["image_sha256"]
    assert crops[0].read_bytes() != first_pixels
    assert len(crops) == 2


def test_legacy_crops_are_not_reused_without_manifest(tmp_path):
    source = tmp_path / "source.png"
    cache = tmp_path / "cache/source"
    cache.mkdir(parents=True)
    synthetic(source)
    Image.new("RGB", (20, 20), "red").save(cache / "b00.png")
    crops = crop_blocks(source, cache.parent)
    assert len(crops) == 2
    assert Image.open(crops[0]).width == 400
    assert (cache / "manifest.json").exists()
