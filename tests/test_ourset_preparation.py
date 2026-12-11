from collections import defaultdict
from pathlib import Path
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin
from tools import prepare_ourset as preparation


class PreparationTests(unittest.TestCase):
    def test_parallel_matches_serial_images_masks_and_order(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / 'source'
            scenes = {}
            for scene in ('Boston', 'Sydney'):
                image = np.random.default_rng(42).integers(0, 256, (3, 512, 1024), dtype=np.uint8)
                road = np.zeros((1, 512, 1024), dtype=np.uint8)
                road[:, 20:40] = 1
                occlusion = np.zeros_like(road)
                occlusion[:, 25:30] = 2
                for directory, name, array in (
                    ('Image', f'{scene}.tif', image),
                    ('Road_Label_Pixel', f'{scene}_road_label.tif', road),
                    ('Occlusion_Label_Pixel', f'{scene}_occlusion_label.tif', occlusion)):
                    path = source / directory / name
                    path.parent.mkdir(exist_ok=True, parents=True)
                    with rasterio.open(path, 'w', driver='GTiff', width=1024, height=512,
                                       count=len(array), dtype='uint8',
                                       transform=from_origin(10, 20, 1, 1)) as dst:
                        dst.write(array)
                scenes[scene] = [preparation.Tile(f'{scene}_0', 'train', 0, 0),
                                 preparation.Tile(f'{scene}_1', 'test', 512, 0)]
            outputs = []
            for workers in (1, 2):
                output = root / f'output{workers}'
                for split in preparation.PARTITIONS:
                    for directory in ('image', '2c_label', '4c_label', 'features'):
                        (output / split / directory).mkdir(parents=True)
                manifests = defaultdict(list)
                preparation.prepare_scenes(source, output, scenes, ['Sydney', 'Boston'], manifests, workers)
                files = {p.relative_to(output).as_posix(): p.read_bytes() for p in output.rglob('*.png')}
                outputs.append((dict(manifests), files))
            self.assertEqual(outputs[0], outputs[1])
            self.assertEqual(outputs[0][0]['train', 'ourset2'][0]['image'], 'train/image/Sydney_0.png')


if __name__ == '__main__':
    unittest.main()
