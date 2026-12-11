"""Build the OurSet-2 and OurSet-4 paper splits from the public GeoTIFFs."""

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window


TILE_SIZE = 512
SPLIT_FILE = Path(__file__).resolve().parents[1] / "splits" / "ourset_512.csv"
BENCHMARKS = {"ourset2": "2c", "ourset4": "4c"}
PARTITIONS = ("train", "test")


@dataclass(frozen=True)
class Tile:
    patch_id: str
    split: str
    x: int
    y: int


def read_split():
    scenes = defaultdict(list)
    with SPLIT_FILE.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            scenes[row["scene"]].append(
                Tile(row["patch_id"], row["split"], int(row["x"]), int(row["y"]))
            )
    return scenes


def prepare_scene(source, output, scene, tiles, manifests):
    image_path = source / "Image" / f"{scene}.tif"
    road_path = source / "Road_Label_Pixel" / f"{scene}_road_label.tif"
    occlusion_path = source / "Occlusion_Label_Pixel" / f"{scene}_occlusion_label.tif"
    with rasterio.open(image_path) as image, rasterio.open(road_path) as road, rasterio.open(occlusion_path) as occlusion:
        if image.count != 3 or image.dtypes != ("uint8",) * 3:
            raise ValueError(f"{image_path} must contain three 8-bit image bands")
        for label in (road, occlusion):
            if label.count != 1 or label.shape != image.shape:
                raise ValueError(f"{label.name} must be single-band and match {image_path}")

        # Read neighboring windows together while preserving the archived IDs and split.
        for tile in sorted(tiles, key=lambda tile: (tile.y, tile.x)):
            if tile.x + TILE_SIZE > image.width or tile.y + TILE_SIZE > image.height:
                raise ValueError(f"{tile.patch_id} falls outside {image_path}")
            window = Window(tile.x, tile.y, TILE_SIZE, TILE_SIZE)
            rgb = image.read(window=window).transpose(1, 2, 0)
            road_pixels = road.read(1, window=window) == 1
            occlusion_ids = occlusion.read(1, window=window)

            # OurSet-2 keeps occlusion only on labeled road pixels. OurSet-4
            # gives the three original occlusion classes priority over the road mask.
            binary_occlusion = road_pixels.astype(np.uint8)
            binary_occlusion[road_pixels & (occlusion_ids > 0)] = 2
            typed_occlusion = np.zeros(road_pixels.shape, dtype=np.uint8)
            typed_occlusion[road_pixels & (occlusion_ids == 0)] = 1
            for label_id in (1, 2, 3):
                typed_occlusion[occlusion_ids == label_id] = label_id + 1
            masks = {"ourset2": binary_occlusion, "ourset4": typed_occlusion}

            partition = Path(tile.split)
            image_rel = partition / "image" / f"{tile.patch_id}.png"
            feature_rel = partition / "features" / f"{tile.patch_id}.pt"
            Image.fromarray(rgb).save(output / image_rel)
            for benchmark, suffix in BENCHMARKS.items():
                label_rel = partition / f"{suffix}_label" / f"{tile.patch_id}_{suffix}.png"
                Image.fromarray(masks[benchmark]).save(output / label_rel)
                manifests[tile.split, benchmark].append({
                    "image": image_rel.as_posix(),
                    "label": label_rel.as_posix(),
                    "feature": feature_rel.as_posix(),
                })
    print(f"{scene}: {len(tiles)} tiles", flush=True)


def prepare_scene_task(task):
    source, output, scene, tiles = task
    manifests = {(split, benchmark): [] for split in PARTITIONS for benchmark in BENCHMARKS}
    prepare_scene(source, output, scene, tiles, manifests)
    return manifests


def prepare_scenes(source, output, scenes, selected, manifests, workers=1):
    tasks = [(source, output, scene, scenes[scene]) for scene in dict.fromkeys(selected)]
    if workers == 1:
        results = map(prepare_scene_task, tasks)
        for result in results:
            for key, records in result.items():
                manifests[key].extend(records)
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            # map preserves scene order, so manifest bytes match the serial run.
            for result in executor.map(prepare_scene_task, tasks):
                for key, records in result.items():
                    manifests[key].extend(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="OurSet download or its With_Occlusion_label directory")
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--scene", action="append", help="Prepare only this scene. Repeat to select multiple scenes.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel scene processes (default: serial)")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    source = args.source.resolve()
    if (source / "With_Occlusion_label").is_dir():
        source = source / "With_Occlusion_label"
    if not all((source / name).is_dir() for name in ("Image", "Road_Label_Pixel", "Occlusion_Label_Pixel")):
        parser.error("--source must contain the image, road-label, and occlusion-label directories from OurSet")
    output = args.output.resolve()
    if output.exists():
        parser.error(f"--output must be a new directory: {output}")

    scenes = read_split()
    selected = args.scene or list(scenes)
    unknown = set(selected) - scenes.keys()
    if unknown:
        parser.error(f"Unknown scene(s): {', '.join(sorted(unknown))}. Available scenes: {', '.join(scenes)}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".ourset-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        manifests = {}
        for split in PARTITIONS:
            for folder in ("image", "2c_label", "4c_label", "features"):
                (staging / split / folder).mkdir(parents=True)
            for benchmark in BENCHMARKS:
                manifests[split, benchmark] = []

        prepare_scenes(source, staging, scenes, selected, manifests, args.workers)

        for (split, benchmark), records in manifests.items():
            path = staging / f"{split}_{benchmark}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as stream:
                for record in records:
                    stream.write(json.dumps(record) + "\n")
        staging.rename(output)
    print(f"Prepared dataset at {output}")


if __name__ == "__main__":
    main()
