# Full OurSet-2 reproduction

Use the released ConvNeXt-Base OurNet implementation and the archived official
split in `splits/ourset_512.csv`: 7,967 train and 1,994 test tiles across nine
scenes. The Sydney 234/56/73 development split is paused. Keep its data and outputs.

The paper describes a different backbone/fusion architecture; the release does
not resolve that correspondence. Here the model and losses follow the public
code. The paper does not fully specify checkpoint selection or metric aggregation;
this run uses the released script's final-epoch rule and records the existing
global-pixel evaluator's output separately from reported paper values.

## Official source files and tiling

The official dataset is https://huggingface.co/datasets/RainY197/OurSet.
`splits/ourset_source.json` pins its revision and the sizes/LFS SHA-256 values of
the 27 required GeoTIFFs under `With_Occlusion_label` (17,215,142,622 bytes total).
The downloader verifies existing files, skips matches, resumes `.tif.part` files,
and publishes a completed file only after verification. It downloads no
`Only_Road_label` data. A conflicting completed file is reported, not overwritten.

```bash
cd /opt/data/private/zyt/OurNet-main
python tools/download_ourset.py --output data/raw/OurSet
python tools/download_ourset.py --output data/raw/OurSet --check-only

conda activate ournet-sydney
python tools/prepare_ourset.py --source data/raw/OurSet --output data/ourset --workers 8
```

`prepare_ourset.py` already handles all nine scenes; omit `--scene` and use a new
output directory. It writes the full train/test manifests and 512x512 RGB PNGs
and masks. Its existing OurSet-4 masks are also generated, with no change to label
conversion. Existing Sydney files are left in `data/sydney`.
`--workers 8` processes scenes in parallel using the original crop/label function;
manifest ordering and output bytes match serial preparation (the default).

## DIFT extraction (start manually)

Run in the existing DIFT environment, using the patched SDPA implementation and
local SD 2.1 snapshot. No dependency changes are required. Run training extraction
and test extraction separately:

```bash
conda activate dift
cd /opt/data/private/zyt/OurNet-main
CUDA_VISIBLE_DEVICES=0 python -u tools/extract_ourset_dift.py \
  --manifest data/ourset/train_ourset2.jsonl --split train \
  --model-id checkpoints/stable-diffusion-2-1 --dift-root dift --seed 197

CUDA_VISIBLE_DEVICES=0 python -u tools/extract_ourset_dift.py \
  --manifest data/ourset/test_ourset2.jsonl --split test \
  --model-id checkpoints/stable-diffusion-2-1 --dift-root dift --seed 197
```

Each invocation validates full official membership, distinct aligned image/label/
feature paths, then initializes SD once for missing tiles. Settings: RGB 512x512,
FP32, SDPA, t=181, up_ft_index=0, ensemble_size=8, prompt
`A High Resolution Satellite Image of Road`, output [1280,16,16] CPU FP32.
SD remains frozen. These settings follow the released cache/our established DIFT
configuration; the exact original SD checkpoint and noise/ensemble protocol are
not fully documented by the paper.

The tile seed is `197 + index`, where index is zero-based in the lexicographically
sorted union of all official train and test patch IDs. It is unique across scenes
and independent of manifest order, skipped caches, or which split runs first.
This explicit rule is for this full-data run; it differs from the earlier Sydney
seed rule. Old Sydney feature directories are not imported or overwritten.

Each split's `features/dift_settings.json` records the protocol and resolved model
snapshot. Settings mismatches, unknown-provenance caches and invalid tensors stop
the command. Restart the same command to skip valid files and repeat only missing
tiles. Writes use temporary files followed by rename.

Read-only coverage checks load no SD model and write no files:

```bash
python tools/extract_ourset_dift.py \
  --manifest data/ourset/train_ourset2.jsonl --split train --check-only
python tools/extract_ourset_dift.py \
  --manifest data/ourset/test_ourset2.jsonl --split test --check-only
```

Expected: 7,967/7,967 and 1,994/1,994 valid caches, exit 0. Missing caches return 1.
Full FP32 tensor payloads occupy about 13.1 GB, plus serialization metadata.

## Training (start manually)

After the training caches are ready, use the existing pretrained
`checkpoints/convnext_base_22k_224.pth`, not the released full OurNet weights.
SwanLab uses the previously configured account. Install `requirements-train.txt`
and run `swanlab login` only if not already prepared.

```bash
conda activate ournet-sydney
cd /opt/data/private/zyt/OurNet-main
CUDA_VISIBLE_DEVICES=0 python -u train.py \
  --official-ourset2 --manifest data/ourset/train_ourset2.jsonl \
  --output outputs/ourset2_official_seed197 \
  --backbone-weights checkpoints/convnext_base_22k_224.pth \
  --num-classes 3 --epochs 100 --batch-size 8 --workers 8 \
  --lr 2e-4 --seed 197 --swanlab-mode online --swanlab-project OurNet \
  --experiment-name ourset2-official-seed197
```

`--official-ourset2` is mutually exclusive with `--val-manifest`. It validates
the complete 7,967-member official train split and requires 100 epochs, batch 8,
lr=2e-4, three classes and pretrained initialization (or a full resume checkpoint).
Adam and the unchanged three-part loss are retained. Learning rates by epoch:
1-50: 2e-4; 51-70: 4e-5; 71-85: 8e-6; 86-100: 1.6e-6.
There is no validation or test loading, early stopping, or best checkpoint.
The shuffled training loader uses the global RNG as in the released script.
No AMP or augmentation is added.

`config.json` records the protocol, final checkpoint selection and training
manifest hash. Local JSONL and SwanLab record loss components and learning rate.
`last.pth` is written every epoch, `epoch_*.pth` every 10 epochs, and `final.pth`
after epoch 100. Recovery checkpoints do not change which epoch is evaluated.

To resume, repeat the same command with the same output/settings and replace
`--backbone-weights ...` with:

```bash
  --resume outputs/ourset2_official_seed197/last.pth
```

Resume restores model, optimizer, scheduler and RNG at the next epoch boundary.
Keep the code commit and complete training configuration unchanged. A research
checkpoint cannot resume this protocol. Online SwanLab resume keeps the saved ID;
`--swanlab-mode offline` is available for disconnected logging.

## Fixed final evaluation (start manually)

After training finishes and test DIFT caches are ready:

```bash
conda activate ournet-sydney
CUDA_VISIBLE_DEVICES=0 python -u evaluate.py \
  --manifest data/ourset/test_ourset2.jsonl \
  --checkpoint outputs/ourset2_official_seed197/final.pth \
  --output outputs/ourset2_official_seed197_test \
  --num-classes 3 --batch-size 1 --workers 4 --expected-samples 1994
```

Expected sample/pixel counts: 1,994 and 522,715,136. `metrics.json`/`metrics.csv`
report visible/occluded/complete-road P/R/F1/IoU and confusion matrices. Aggregation
is over all pixels, with argmax class predictions and complete-road OR fusion
at binary threshold 0.5. APLS is not computed. Use a new output directory; do not
choose epochs or thresholds using these test scores.

## Code checks

```bash
python -m unittest discover -s tests -v
```

Tests use synthetic tensors and a small CPU model for checkpoint/resume checks.
They do not start actual dataset feature extraction or OurNet training.
