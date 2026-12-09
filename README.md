<div align="center">

# WorldTriage: Typed Evidence Repair for Multimodal World Models

**Yupeng Tang**, Georgia Institute of Technology

AAAI 2027

[![Paper with appendix](https://img.shields.io/badge/Paper-with%20appendix-b71c1c)](docs/static/worldtriage_extended.pdf)
[![Project page](https://img.shields.io/badge/Project-page-1565c0)](https://yupengtang.github.io/worldtriage)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-worldtriage-ffb000)](https://huggingface.co/yupengtang/worldtriage)
[![Features](https://img.shields.io/badge/%F0%9F%A4%97%20Features-worldtriage--features-ffb000)](https://huggingface.co/datasets/yupengtang/worldtriage-features)
[![Python 3.11](https://img.shields.io/badge/python-3.11-3776ab)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/code-MIT-2e7d32)](LICENSE)

</div>

**TL;DR.** A frozen multimodal world model can receive evidence that is present
but corrupted. WorldTriage reads the model's own predictive state, routes local
noise and a contiguous foreign suffix to different conservative estimators,
replays the corrected history through the frozen belief update, and leaves the
input unchanged whenever no repair is supported. On held-out EPIC-KITCHENS
windows it lowers conflict rollout risk by 1.095 nats [0.908, 1.290] across
three independently trained world models while keeping delay, staleness and
clean streams within 0.016 nats.

<p align="center">
  <img src="docs/static/overview.svg" width="92%" alt="WorldTriage overview: world-model pass, typed repair, replay and rollout">
</p>

## Results

Held-out EPIC results under the strictly causal protocol, mean over three
independently trained world models, 288 windows from 67 test videos per family.
Risk gain is corrupted-stream risk minus repaired-stream risk (nats, higher is
better); R@1 gains are percentage points. Every row uses the same corrupted
batches and routing masks and changes only the payload operator (Table 2 of the
paper; paired 95% intervals for every entry are in `tables/` after running
`scripts/make_tables.py`).

| Payload operator on WorldTriage's routes | Clean | Delay | Stale | Noise | Conflict | Joint | Conflict video R@1 | Conflict audio R@1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **WorldTriage** | -0.008 | 0.000 | -0.016 | 0.018 | **1.095** | **0.912** | 4.36 | 12.23 |
| Conflict branch only | -0.008 | 0.000 | -0.016 | -0.013 | 1.094 | 0.861 | 4.35 | 12.23 |
| Shrink noise, delete conflict | -0.009 | -0.010 | -0.023 | -0.035 | 1.177 | 0.896 | 4.40 | 13.94 |
| Delete every routed event | -0.011 | -0.011 | -0.025 | -0.660 | 1.177 | 0.052 | 4.52 | 13.86 |
| Soft payload gate | 0.000 | 0.000 | 0.000 | -0.076 | 0.181 | -0.030 | 1.19 | 0.98 |
| Swapped estimators | 0.000 | 0.000 | 0.001 | 0.014 | -0.117 | -0.109 | -0.02 | -1.49 |

Beyond the main EPIC setting (model-mean risk gain with paired 95%
video-cluster intervals):

| Setting | Risk gain (nats) |
|---|---:|
| AVE, conflict / joint | 0.215 [0.135, 0.308] / 0.319 [0.222, 0.428] |
| Off-grid suffix fractions 0.375 / 0.625 | 0.313 [0.171, 0.446] / 0.803 [0.587, 1.036] |
| Ordered segment from a real donor video, EPIC / AVE | 0.776 [0.594, 0.971] / 0.466 [0.356, 0.582] |
| Receiver world models with Transformer encoders | 1.276 [1.069, 1.483] |
| Posterior-mean world models, conflict / joint | 0.970 [0.785, 1.159] / 0.829 [0.644, 1.014] |

## Installation

```bash
git clone https://github.com/yupengtang/worldtriage.git
cd worldtriage
conda env create -f environment.yml
conda activate worldtriage
python -m pytest -q
```

The pinned versions in `requirements.txt` are the ones used for every reported
run (Python 3.11.15, PyTorch 2.13.0 with CUDA 12.6). `tests/test_smoke.py`
pushes one corrupted window through a world model, both routers and the repair
operators on CPU in under a minute, with no data or checkpoints.

## Pretrained checkpoints

All 54 released files (world models, routers and frozen policies, 1.28 GB) are on
the Hugging Face Hub. One call downloads them and rebuilds a trained instance:

```python
from worldtriage.hub import load_pretrained

world, noise_router, conflict_router, policy = load_pretrained("epic", seed=0)
```

`load_pretrained` accepts `"epic"`, `"ave"` and `"epic_meanprop"` with seeds 0, 1
and 2. To evaluate the checkpoints with the scripts below, download them once
and point `WORLDTRIAGE_CHECKPOINTS` at the folder:

```bash
hf download yupengtang/worldtriage --local-dir checkpoints
export WORLDTRIAGE_CHECKPOINTS=$PWD/checkpoints
```

## Data preparation

WorldTriage uses cached frame-level features of EPIC-KITCHENS-100 and AVE. Raw
videos are never redistributed; obtain them from the official sources and accept
their licenses.

**EPIC-KITCHENS-100.** Clone the official annotation and download-script
repositories, then stream, encode and delete each video:

```bash
git clone https://github.com/epic-kitchens/epic-kitchens-100-annotations third_party/epic-kitchens-100-annotations
git clone https://github.com/epic-kitchens/epic-kitchens-download-scripts third_party/epic-kitchens-download-scripts
export EPIC_ANNOTATIONS=$PWD/third_party/epic-kitchens-100-annotations
export EPIC_DOWNLOAD_SCRIPTS=$PWD/third_party/epic-kitchens-download-scripts
export WORLDTRIAGE_DATA=$PWD/data
python scripts/cache_epic_features.py --participants P01,P02 --out $WORLDTRIAGE_DATA/cache/epic
```

`scripts/epic_download.py` reads the official video list and fetches videos only
from the EPIC-KITCHENS servers at data.bris.ac.uk. Run the caching command once
per group of participants; each video becomes one parquet table of V-JEPA 2
video, AST audio and MiniLM narration embeddings, and the video file is deleted
after encoding.

**AVE.** Download the videos and annotation files from the official AVE
release (Tian et al., ECCV 2018), then cache and deduplicate by YouTube source ID:

```bash
python scripts/cache_ave_features.py --manifest AVE_Dataset/Annotations.txt --video-root AVE_Dataset/AVE --out $WORLDTRIAGE_DATA/cache/ave
python scripts/finalize_ave_cache.py --metadata AVE_Dataset --cache $WORLDTRIAGE_DATA/cache/ave
```

`finalize_ave_cache.py` removes repeated source IDs and makes the training,
development and test manifests disjoint, with test then development precedence.

If the EPIC feature cache is published on the Hub, it can be downloaded instead
of running the caching step:

```bash
hf download yupengtang/worldtriage-features --repo-type dataset --local-dir $WORLDTRIAGE_DATA/cache
```

## Strictly causal protocol

Every test result uses one evaluation protocol, implemented in
`worldtriage/protocol/causal_data.py` and applied when windows are loaded, so
the cache itself is protocol-free. A cached video feature centered at `c` covers
raw frames in `[c-2, c+1.9375]` s and an audio feature covers `[c-1, c+1)` s, so
at cutoff `T` a video feature enters the window only if `c+2 <= T` and an audio
feature only if `c+1 <= T`. Targets start at or after `T`. The fixed gallery holds
512 EPIC or 256 AVE development negatives from videos disjoint from the test set.
Masked and padded steps are exact no-ops of the frozen filter
(`worldtriage/protocol/padding_safe_world.py`). Each batch has one corrupted
realization and one pair of routing masks shared by every operator, and
intervals are percentile intervals from 10,000 paired video-cluster bootstrap
replicates.

## Training

The commands below train seed `S` of the EPIC pipeline; replace `epic` by `ave`
and `configs/world_epic.yaml` by `configs/world_ave.yaml` for AVE.

```bash
# 1. world model (corruption-augmented, frozen afterwards)
python -m worldtriage.train.train cfg=configs/world_epic.yaml run.seed=$S run.name=world_epic_s$S
mkdir -p checkpoints/epic && cp runs/world_epic_s$S/best.pt checkpoints/epic/world_s$S.pt

# 2. routers on the frozen world model
python scripts/train_noise_router.py ckpt=checkpoints/epic/world_s$S.pt seed=$S steps=2000 \
  out=checkpoints/epic/noise_router_s$S.pt
python scripts/train_conflict_router.py ckpt=checkpoints/epic/world_s$S.pt seed=$S steps=1500 \
  out=checkpoints/epic/conflict_router_s$S.pt

# 3. risk-constrained calibration on development videos, then freeze the policy
python -m worldtriage.eval.typed_repair_eval ckpt=checkpoints/epic/world_s$S.pt \
  router=checkpoints/epic/conflict_router_s$S.pt noise_router=checkpoints/epic/noise_router_s$S.pt \
  partition=dev mode=grid severity=3 noise_thresholds=.70,.80,.90,.95 \
  conflict_thresholds=.90,.95,.975,.99 noise_blends=.25 conflict_blends=.75 \
  families=delay,stale,noise,conflict operator=typed bs=24 batches=12 gallery=512 mc=8 \
  out=results/raw/calibration_dev_s$S.json
python scripts/select_policy.py results/raw/calibration_dev_s$S.json --max-worst-drop .02 \
  --out checkpoints/epic/policy_s$S.json
```

The other released instances use the same scripts: posterior-mean world models
add `model.stochastic=false train.steps=12000` to step 1, clean-only world models
use `configs/world_epic_clean_only.yaml`, and the receiver world models with
Transformer observation encoders use `configs/receiver_epic.yaml`. The payload-only
router control adds `feature_mode=payload` to `train_conflict_router.py`, and the
per-event Transformer control uses `scripts/train_sequence_router.py`.

## Reproducing every table and figure

Each line of `configs/strict_tasks.txt` is one independent single-GPU
evaluation of the released checkpoints (37 in total):

```bash
for label in $(cut -d' ' -f1 configs/strict_tasks.txt); do scripts/run_strict.sh $label; done
python -m worldtriage.protocol.summarize_strict results/strict_summary.json results/raw/strict/*.json
```

The AVE, off-grid, receiver and anticipation results come from the paired
evaluator:

```bash
for seed in 0 1 2; do
  for kind in epic epic_dev ave receivers offgrid anticipation; do scripts/run_paired.sh $kind $seed; done
done
python -m worldtriage.protocol.summarize_paired --require-corrected \
  --results results/raw/paired/paired_epic_s{0,1,2}.json --dev results/raw/paired/dev_epic_s{0,1,2}.json \
  --out results/summary_epic.json
```

and likewise `summary_ave.json`, `summary_receivers.json`,
`summary_offgrid0375.json` and `summary_offgrid0625.json` from the matching raw
files. The anticipation summary is

```bash
python -m worldtriage.protocol.summarize_anticipation \
  --results results/raw/paired/anticipation_s{0,1,2}/results.json \
  --out results/summary_anticipation.json
```

The summaries behind the paper are included in `results/`, so tables and
figures can be regenerated without a GPU. The figure scripts also need LaTeX,
Ghostscript and poppler-utils (`pdffonts`, `pdftotext`).

```bash
mkdir -p figs
python scripts/make_tables.py results/strict_summary.json results/latency_h100.json
python scripts/make_evidence_figure.py results/strict_summary.json figs/fig_evidence.pdf
CAL_OUT=figs/fig_calibration.pdf python scripts/make_calibration_figure.py
python scripts/make_overview_figure.py figs/fig_overview.pdf
```

`make_tables.py` writes every main-paper and appendix table to `tables/` and
every number quoted in the text to `tables/numbers.json`. It also checks that the
strict operator run reproduces the paired evaluator's WorldTriage numbers. The
latency measurement in the appendix is `python scripts/measure_latency.py` on one
GPU.

| Paper item | Produced by |
|---|---|
| Table 2, appendix operator, paired, predictive, per-seed, oracle, router, change-point, strength and generator-shift tables, Fig. 2b | `run_strict.sh` labels, `summarize_strict`, `make_tables.py`, `make_evidence_figure.py` |
| AVE, off-grid extent, receiver and anticipation tables, Fig. 2a | `run_paired.sh`, `summarize_paired`, `summarize_anticipation`, `make_tables.py`, `make_evidence_figure.py` |
| Calibration figure | `typed_repair_eval` in `mode=grid`, `make_calibration_figure.py` |
| Latency | `measure_latency.py` |

## Repository layout

```
worldtriage/data/       event windows and controlled corruption families
worldtriage/models/     stochastic event world model and the Transformer-encoder receiver
worldtriage/eval/       routers, typed conservative estimators, calibration
worldtriage/protocol/   strictly causal loading, padding-safe filter, paired evaluators, summaries
worldtriage/hub.py      checkpoint loading from a folder or the Hugging Face Hub
scripts/                feature caching, router training, policy selection, tables and figures
configs/                world-model configs and the strict evaluation task list
results/                summaries behind every number in the paper
docs/                   project page
```

## Citation

```bibtex
@inproceedings{tang2027worldtriage,
  title     = {WorldTriage: Typed Evidence Repair for Multimodal World Models},
  author    = {Tang, Yupeng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

The code is released under the MIT License (`LICENSE`). All checkpoints and
the cached EPIC features are released under CC BY-NC 4.0. Use of EPIC-derived
files must also follow the EPIC-KITCHENS-100 terms, and use of AVE-derived
checkpoints the AVE dataset terms.

## Acknowledgments

This research was supported in part through research cyberinfrastructure
resources and services provided by the Partnership for an Advanced Computing
Environment (PACE) at the Georgia Institute of Technology, Atlanta, Georgia,
USA. We thank the authors of EPIC-KITCHENS-100, AVE, V-JEPA 2, AST and MiniLM for
releasing their data and models.
