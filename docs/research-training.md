# Sydney research training

**Paused:** the current experiment follows [the full official OurSet-2 protocol](official-ourset2.md).
The commands below retain the previous development setup for reference.

This baseline uses the **released ConvNeXt-Base implementation**, not a reconstruction
of the paper's ResNeXt-101/cross-attention architecture. The model architecture,
parameter names, three component losses, and their sum remain unchanged. Published
OurNet checkpoints remain compatible with `infer.py`. A ResNeXt-101 reconstruction
would require a separate model and newly trained weights.

## Fixed split

`splits/sydney_research_v1.csv` is the versioned experiment protocol:

| Subset | Rule within the original split | Tiles |
| --- | --- | ---: |
| Training | Original train and x < 7680 | 234 |
| Validation | Original train and x >= 7680 | 56 |
| Test | Original test, unchanged | 73 |

Coordinates are pixel offsets in the original Sydney scene. There is **no buffer**:
the training and validation regions meet at x=7680. Original test tiles are spatially
interspersed, so this is not an independent-city benchmark. Validation is for model
selection; the test manifest must not be passed as `--val-manifest`.

Materialize the two new manifests without moving or copying images, labels, or
features. Validation paths still refer to `train/image`, `train/2c_label`, and
`train/features`. The original train/test manifests are preserved.

```bash
conda activate ournet-sydney
cd /opt/data/private/zyt/OurNet-main
python tools/prepare_research_split.py --data-root data/sydney
```

Prepare DIFT features for **all 290 original train tiles** (234 training + 56
validation), using the same local SD checkpoint, 512x512 input, t=181,
up_ft_index=0, ensemble_size=8, and road prompt as the test set. Keep extraction in
the separate DIFT environment and reuse one SDFeaturizer across tiles.

### Extract the 290 training-region DIFT features

Upload the downloaded backbone file to:
`/opt/data/private/zyt/OurNet-main/checkpoints/convnext_base_22k_224.pth`.
It is used later by OurNet training; DIFT extraction does not load it.

Update the existing research branch before running the new extractor. Commit any
server-side code edits first if the working tree is dirty; do not overwrite them.

```bash
cd /opt/data/private/zyt/OurNet-main
git status --short
git switch codex/research-training
git pull --ff-only origin codex/research-training
conda activate dift

CUDA_VISIBLE_DEVICES=0 python -u tools/extract_sydney_dift.py \
  --manifest data/sydney/train_ourset2.jsonl \
  --model-id checkpoints/stable-diffusion-2-1 \
  --dift-root dift --seed 197
```

Use the **original 290-tile manifest**, not the 234-tile research training
manifest. The extractor validates its membership against the versioned Sydney
split and does not process the test set. Both research subsets continue referring
to the same `data/sydney/train/features/Sydney_<ID>.pt` files.

The script loads local SD 2.1 once, requires the existing SDPA patch, and uses FP32
without autocast. Fixed settings: RGB 512x512, t=181, up_ft_index=0,
ensemble_size=8, prompt `A High Resolution Satellite Image of Road`. Each tile
uses seed `197 + numeric tile ID`; seeds therefore do not depend on processing
order or skipped files. This records a reproducible extraction protocol, not a
guarantee of bitwise equivalence across hardware or software versions.

Progress has two stages: `Checking caches`, then `Extracting DIFT`. Local model
initialization happens between them and can take time without advancing a tile
progress bar. Completed outputs are finite FP32 tensors of shape [1280,16,16].
New files are saved through a temporary file and renamed only after saving.
An interrupted run can be restarted with the exact same command; valid completed
features are reused and the unfinished tile is repeated with its original seed.

`data/sydney/train/features/dift_settings.json` records the model snapshot path,
prompt, timestep, layer, ensemble, seed rule, precision, and backend. The extractor
refuses a conflicting protocol, invalid existing feature, or existing features
without a settings record; it does not silently overwrite or claim provenance
for unknown caches. Shapes and finite values alone cannot establish provenance.

After completion, check all 290 files without loading SD or using a GPU:

```bash
python tools/extract_sydney_dift.py \
  --manifest data/sydney/train_ourset2.jsonl --check-only
```

Expected: `Valid caches: 290/290; missing: 0`, exit status 0. Missing features
return status 1; invalid existing features raise an error with the path.
These files are needed for later training/validation; this command performs no
OurNet prediction or test evaluation. Data, metadata, and feature caches remain
ignored by Git.

## Install and authenticate SwanLab

Only install these training dependencies in `ournet-sydney`, not in `dift`.
SwanLab 0.10.7 supports Python >=3.9 and does not require changing PyTorch.

```bash
conda activate ournet-sydney
python -m pip install -r requirements-train.txt
python -m pip check
swanlab login
```

Enter the API key at the interactive login prompt. Do not put it in commands,
configuration files, or Git. The default SwanLab project is `OurNet`; optionally
pass `--swanlab-workspace YOUR_WORKSPACE` for a team workspace.

## Baseline training

Prepare the compatible ConvNeXt-Base backbone checkpoint shown below first. The
loader checks that all encoder stage/downsampling keys exist and reports missing
and unexpected keys. Classification checkpoint `norm`/`head` keys and the extra
output normalization layers can differ; incompatible tensor shapes raise an error.
Omitting `--backbone-weights` explicitly selects random initialization, a different
experiment. Do not use the complete released OurNet checkpoint as backbone weights.

```bash
python train.py \
  --manifest data/sydney/train_research_ourset2.jsonl \
  --val-manifest data/sydney/val_research_ourset2.jsonl \
  --output outputs/sydney_baseline_seed197 \
  --backbone-weights checkpoints/convnext_base_22k_224.pth \
  --num-classes 3 --epochs 100 --batch-size 8 --workers 8 \
  --lr 2e-4 --seed 197 --best-metric occluded/f1 \
  --swanlab-mode online --swanlab-project OurNet \
  --experiment-name convnext-base-sydney-baseline-seed197
```

The optimizer remains Adam. The learning rate is multiplied by 0.2 after epochs
50, 70, and 85. FP32 training is retained; no AMP or augmentation has been added.
Validation accumulates confusion matrices over the complete validation set;
visible/occluded results use argmax classes, and complete roads use the released
OR fusion with the binary head threshold 0.5. Metrics are percentages, not
per-image averages. Undefined ratios are `null` locally and omitted from SwanLab.

Training and validation show batch progress. SwanLab and local JSONL files record
the total, classification CE+Dice, complete-road BCE+Dice, boundary L1 losses,
learning rate, validation metrics, best score, and best epoch. Batch logging defaults
to every 10 optimization steps (`--log-every`). Epoch losses are sample-weighted
averages of the batch losses; the optimized loss itself is unchanged.

## Checkpoints and resume

| File | Meaning |
| --- | --- |
| `last.pth` | Latest completed epoch; saved every epoch |
| `best.pth` | Highest validation occluded F1 by default |
| `epoch_0010.pth`, etc. | Periodic full checkpoint, every 10 epochs by default |
| `final.pth` | Final completed epoch |
| `config.json` | Initial settings, manifest hashes, code commit, initialization report |
| `train.jsonl`, `batches.jsonl` | Epoch and sampled batch records |
| `resume.jsonl` | Resumption events |
| `swanlog/` | SwanLab local logs |

All checkpoints include model, optimizer, scheduler, Python/NumPy/PyTorch/CUDA RNG,
data-loader generators, global step, best score/epoch, and SwanLab run ID.
`infer.py` can load their `model` entry without any change.

Resume at the next epoch boundary. Work in an interrupted, incomplete epoch is
repeated; this does not implement mid-batch resumption. Keep the original total
epochs, batch size, workers, learning rate, seed, manifests, class count, boundary
sigma, best-metric definition, and code commit. `--backbone-weights` is not needed
because the complete model is restored. Use the original output directory.

```bash
python train.py \
  --manifest data/sydney/train_research_ourset2.jsonl \
  --val-manifest data/sydney/val_research_ourset2.jsonl \
  --output outputs/sydney_baseline_seed197 \
  --resume outputs/sydney_baseline_seed197/last.pth \
  --num-classes 3 --epochs 100 --batch-size 8 --workers 8 \
  --lr 2e-4 --seed 197 --best-metric occluded/f1 \
  --swanlab-mode online --swanlab-project OurNet \
  --experiment-name convnext-base-sydney-baseline-seed197
```

Online resume reuses the recorded SwanLab run ID with `resume="must"`; local state
restoration and cloud log continuation are separate operations. If a crash occurs
mid-epoch, cloud batch records can extend beyond the last completed local epoch;
repeated optimization steps are explicitly numbered by `global_step`.

For a disconnected server use `--swanlab-mode offline`, then upload with
`swanlab sync PATH_TO_OFFLINE_RUN`. Offline resume creates another local logging
segment rather than claiming to append to a cloud run. `--swanlab-mode disabled`
is for tests without the SDK. Online initialization failures are surfaced rather
than silently switching to offline mode.

## Evaluate the fixed test set

Use `best.pth` chosen by validation occluded-road F1. This command evaluates the
fixed 73 Sydney test tiles; it does not select another checkpoint or update the
model. Run in `ournet-sydney`, with the existing test DIFT caches in place:

```bash
conda activate ournet-sydney
cd /opt/data/private/zyt/OurNet-main
CUDA_VISIBLE_DEVICES=0 python -u evaluate.py \
  --manifest data/sydney/test_ourset2.jsonl \
  --checkpoint outputs/sydney_baseline_seed197/best.pth \
  --output outputs/sydney_baseline_seed197_test \
  --num-classes 3 --batch-size 1 --workers 4 --expected-samples 73
```

The output directory must be new or empty. A repeat can use a different output
directory. The default batch size is 1, matching the previous official-checkpoint
Sydney evaluation. There is a test batch progress bar. Full training checkpoints
and released OurNet weights are both supported by the strict model loader.

Outputs:

- `metrics.json`: percentage P/R/F1/IoU for visible, occluded, and complete roads;
  raw class and fused-road confusion matrices; sample/pixel counts; manifest path
  and hash; checkpoint path; evaluation code version and metric settings.
- `metrics.csv`: the same metric values in a comparison-friendly table.

Metrics reuse `ournet.metrics.RoadMetrics`, exactly as training validation does:
all pixels are accumulated before scores are calculated; class predictions use
argmax; complete roads use `(classes > 0) OR (roadwo_masks >= 0.5)` with ground truth
`label > 0`. Confusion-matrix rows are ground truth, columns are prediction.
Undefined values are JSON `null` and empty CSV fields. FP32 inference is retained.
This entry point calculates pixel metrics, not APLS, and saves no prediction images.
It writes local reports without starting another SwanLab run.

For 73 tiles of 512x512, `num_samples` should be 73 and `num_pixels` 19136512.
The checkpoint and source dataset are only read. Do not pass the validation
manifest in place of the final test manifest, or use test scores to choose epochs.

The entry point also accepts a complete OurSet manifest and `--num-classes 5`.
For five classes it reports merged occlusion metrics and the individual tree,
building, and other occlusion metrics. Set `--expected-samples` to the size of
that fixed protocol (1994 for the complete public test split).

No API keys, data, weights, cached features, or output artifacts are tracked by Git.
See the official SwanLab API for mode and resume behavior:
https://docs.swanlab.cn/api/py-init.html and https://docs.swanlab.cn/api/cli-swanlab-sync.html.

## Code verification

```bash
python -m unittest discover -s tests -v
```

Tests cover the fixed split, inference-consistent metric aggregation, unchanged
loss values and gradients, encoder checkpoint compatibility, checkpoint selection,
and interrupted/resumed training versus uninterrupted training. Recovery tests use
a small stochastic CPU network, including shuffled loading with 0 and 2 workers;
they are not a full OurNet training experiment.
