<div align="center">

# OurNet

**Occlusion Urban Road Extraction Network**

From global urban high-resolution benchmark dataset to guided generation method

Ruoyu Yang · Yinhe Liu · Yanfei Zhong

**IEEE Transactions on Image Processing (TIP), 2026**

[![Paper on IEEE Xplore](https://img.shields.io/badge/Paper-IEEE%20Xplore-125E8A?style=flat-square)](https://ieeexplore.ieee.org/document/11812852)
[![OurNet project page](https://img.shields.io/badge/Project-OurNet-2E6650?style=flat-square)](https://rsidea.whu.edu.cn/ournet.htm)
[![OurSet dataset on Hugging Face](https://img.shields.io/badge/Dataset-OurSet-A85E15?style=flat-square)](https://huggingface.co/datasets/RainY197/OurSet)
[![Pretrained OurNet weights](https://img.shields.io/badge/Weights-GitHub%20Releases-525F75?style=flat-square)](https://github.com/WanderRainy/OurNet/releases/tag/weights-v1)

[Prepare OurSet](#rebuild-the-official-splits) · [Quick start](#quick-start) · [Training](#training) · [Results](#results) · [Citation](#citation)

[![OurNet road extraction in central and residential Sydney](docs/assets/sydney-teaser.jpg)](docs/assets/sydney-results.png)

**Large-scale road extraction in Sydney.** Yellow marks visible roads and red marks occluded road segments. Select the image for the city-wide result.

</div>

## Overview

OurNet recovers urban roads hidden by buildings, trees, and other obstacles in high-resolution satellite imagery. A ConvNeXt-based network extracts visible roads, and a relation-guided module uses those road features and Stable Diffusion features to recover missing segments. Boundary distance loss helps preserve the geometry of the completed roads.

<p align="center">
  <img src="docs/assets/architecture.png" alt="OurNet architecture with visible-road extraction and diffusion-guided road completion branches" width="620">
</p>

## OurSet dataset

OurSet contains **20,988** image patches and **77,665** annotated occlusion instances from approximately 0.5 m WorldView-3 imagery. Download the full-scene GeoTIFFs and pixel labels directly from [Hugging Face](https://huggingface.co/datasets/RainY197/OurSet).

| Benchmark | Segmentation task | Classes including background |
| --- | --- | ---: |
| OurSet-1 | Complete roads | 2 |
| OurSet-2 | Visible and occluded roads | 3 |
| OurSet-4 | Visible roads and tree, building, and other occlusions | 5 |

### Rebuild the official splits

The [split file](splits/ourset_512.csv) contains the patch ID, train/test membership, and top-left pixel coordinates for each 512 × 512 crop. OurSet-2 and OurSet-4 share **7,967 training** and **1,994 test** patches from the nine scenes with occlusion labels. The coordinates reproduce the windows and file IDs from the archived paper experiments.

The original preparation used non-overlapping windows, skipped crops with more than 80% zero-valued channel samples, and split each scene 80/20 with seed `42`. The script reads the stored windows and partition assignments directly.

Keep the three subdirectories `Image`, `Road_Label_Pixel`, and `Occlusion_Label_Pixel` under `With_Occlusion_label`. Run the [preparation script](tools/prepare_ourset.py) from the repository root with a new output directory. It accepts either the downloaded OurSet root or its `With_Occlusion_label` subdirectory.

```bash
python -m pip install numpy Pillow rasterio
python tools/prepare_ourset.py --source /path/to/OurSet --output data/ourset
```

To prepare a single scene first, add `--scene Sydney`. Only the image TIFF and its two label TIFFs are needed for that scene. The script writes RGB PNGs and integer masks to `train/` and `test/`, and creates `train_ourset2.jsonl`, `test_ourset2.jsonl`, `train_ourset4.jsonl`, and `test_ourset4.jsonl` in the output root. Each manifest specifies the expected `.pt` path under the corresponding split’s `features/` directory.

Class IDs are `0` for background and `1` for visible road. OurSet-2 uses `2` for all occluded roads. OurSet-4 uses `2`, `3`, and `4` for tree, building, and other occlusions, respectively.

## Pretrained weights

| Benchmark | `--num-classes` | Checkpoint |
| --- | ---: | --- |
| OurSet-2 | `3` | [OurNet_OurSet2.pth](https://github.com/WanderRainy/OurNet/releases/download/weights-v1/OurNet_OurSet2.pth) |
| OurSet-4 | `5` | [OurNet_OurSet4.pth](https://github.com/WanderRainy/OurNet/releases/download/weights-v1/OurNet_OurSet4.pth) |

Save the checkpoint for your benchmark in `checkpoints/`. The released training and inference scripts support the three- and five-class models.

## Quick start

### Install

Python 3.9 and a CUDA-compatible PyTorch installation are recommended.

```bash
git clone https://github.com/WanderRainy/OurNet.git
cd OurNet
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Prepare diffusion features

> [!IMPORTANT]
> Training and inference require a precomputed DIFT feature for every RGB patch.

Set up the upstream [DIFT environment](https://github.com/Tsingularity/dift#prerequisites). The example uses its single-image extractor and a public Stable Diffusion 2.1 mirror for an inference smoke test. You can also pass a local Diffusers-compatible model directory to `--model_id`. Run the extractor from the OurNet root after preparing the Sydney scene.

```bash
git clone https://github.com/Tsingularity/dift.git dift
# Activate the DIFT environment before running the extractor.
python dift/extract_dift.py \
  --model_id sd2-community/stable-diffusion-2-1 \
  --input_path data/ourset/test/image/Sydney_290.png \
  --output_path data/ourset/test/features/Sydney_290.pt \
  --img_size 512 512 --t 181 --up_ft_index 0 \
  --prompt "A High Resolution Satellite Image of Road"
```

The archived feature cache used `t=181` and `up_ft_index=0`. Save one aligned `[1280, 16, 16]` tensor per tile at the feature path in its manifest. For batch extraction, reuse one DIFT featurizer across all tiles. To reproduce the reported metrics, use the original Stable Diffusion checkpoint, preprocessing, noise, and ensemble settings.

### Run patch inference

After generating the feature above, switch to the OurNet environment and run inference with the [matching checkpoint](#pretrained-weights).

```bash
python infer.py \
  --image data/ourset/test/image/Sydney_290.png \
  --feature data/ourset/test/features/Sydney_290.pt \
  --checkpoint checkpoints/OurNet_OurSet2.pth \
  --num-classes 3 --output outputs/example
```

The output directory contains `classes.png` (predicted class IDs), `roads.png` (complete-road mask), and `boundary.npy` (boundary response). Add `--device cpu` for CPU inference. Large-scene tiling and stitching are separate steps.

## Training

The current reproduction uses the full official OurSet-2 split: 7,967 training
tiles and 1,994 test tiles. See [full OurSet-2 reproduction](docs/official-ourset2.md)
for source downloads, complete DIFT extraction, training, and resume commands.
The [Sydney development protocol](docs/research-training.md) is paused.

Use the generated training manifest for the benchmark you want and prepare DIFT features at the paths it specifies. Each JSONL record uses paths relative to the manifest. For example:

```json
{"image":"train/image/Sydney_0.png","label":"train/2c_label/Sydney_0_2c.png","feature":"train/features/Sydney_0.pt"}
```

The loader resizes images and label masks to 512 × 512. The feature tensor must already be aligned with the tile.

```bash
CUDA_VISIBLE_DEVICES=0 python train.py \
  --official-ourset2 --manifest data/ourset/train_ourset2.jsonl \
  --output outputs/ourset2_official_seed197 \
  --backbone-weights checkpoints/convnext_base_22k_224.pth \
  --num-classes 3 --epochs 100 --batch-size 8 --swanlab-mode online
```

Install `requirements-train.txt` and run `swanlab login` before online training.
Official OurSet-2 mode checks complete training membership and fixes 100 epochs,
batch 8, Adam 2e-4, and three classes. It requires backbone initialization, performs
no validation, and selects `final.pth`. `last.pth` and periodic checkpoints support
recovery; there is no `best.pth`. Test labels are used only for final evaluation.
Validation-based research training remains available through `--val-manifest`;
it is mutually exclusive with `--official-ourset2`.

Evaluate a fixed labeled test manifest with `evaluate.py --manifest ...
--checkpoint ... --output ...`. It saves pixel metrics and confusion matrices;
see the [Sydney test evaluation instructions](docs/research-training.md#evaluate-the-fixed-test-set).

## Results

F1 scores (%) on occluded roads from Tables 2 and 3 of the [paper](https://ieeexplore.ieee.org/document/11812852).

| Benchmark | Occlusion category | SegFormer (best baseline) | OurNet |
| --- | --- | ---: | ---: |
| OurSet-2 | All occluded roads | 61.00 | **63.04** |
| OurSet-4 | Tree | 62.25 | **64.27** |
| OurSet-4 | Building | 37.14 | **40.66** |
| OurSet-4 | Other | 56.34 | **57.43** |

See the qualitative comparisons and occlusion analysis on the [project page](https://rsidea.whu.edu.cn/ournet.htm#results).

## Citation

```bibtex
@article{yang2026ournet,
  title   = {{OurNet}: Occlusion urban road extraction network: From global urban high-resolution benchmark dataset to guided generation method},
  author  = {Yang, Ruoyu and Liu, Yinhe and Zhong, Yanfei},
  journal = {IEEE Transactions on Image Processing},
  year    = {2026},
  doi     = {10.1109/TIP.2026.3755613}
}
```

## Acknowledgments and license

OurNet was developed by [RSIDEA](https://rsidea.whu.edu.cn/) at the State Key Laboratory of Information Engineering in Surveying, Mapping and Remote Sensing, Wuhan University. The code is available under the [MIT license](LICENSE). OurNet builds on [ConvNeXt](https://github.com/facebookresearch/ConvNeXt) and [DIFT](https://github.com/Tsingularity/dift). See the [third-party notices](THIRD_PARTY.md) and [ConvNeXt license](LICENSE-ConvNeXt).
