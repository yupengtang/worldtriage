---
license: cc-by-nc-4.0
pretty_name: WorldTriage EPIC-KITCHENS-100 features
tags:
  - world-models
  - multimodal
  - egocentric-video
size_categories:
  - n<1K
---

# WorldTriage features (EPIC-KITCHENS-100)

Cached frame-level features used by the AAAI-27 paper *WorldTriage: Typed
Evidence Repair for Multimodal World Models*, so that the experiments can be
reproduced without re-encoding video. Code:
[github.com/yupengtang/worldtriage](https://github.com/yupengtang/worldtriage).

## Contents

`epic/<video_id>.parquet`: one table per EPIC-KITCHENS-100 video with V-JEPA 2
video embeddings (1024-D), AST audio embeddings (768-D) and MiniLM narration
embeddings (384-D), each with its timestamp, plus the narration text, action
and sound-event segments with their class labels and the official split of each
video, all taken from the official annotations. The 700 files cover every video
used in the paper. No video frames or audio waveforms are included.

## One-call download

```bash
hf download yupengtang/worldtriage-features --repo-type dataset --local-dir data/cache
export WORLDTRIAGE_DATA=$PWD/data
```

## License and source

The features are derived from EPIC-KITCHENS-100 (Damen et al., IJCV 2022) and
are shared under its CC BY-NC 4.0 license with attribution. Users must also
follow the EPIC-KITCHENS terms of use. AVE features are not redistributed here;
`scripts/cache_ave_features.py` builds them from the official AVE release.

## Citation

```bibtex
@inproceedings{tang2027worldtriage,
  title     = {WorldTriage: Typed Evidence Repair for Multimodal World Models},
  author    = {Tang, Yupeng},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
@article{damen2022rescaling,
  title   = {Rescaling Egocentric Vision: Collection, Pipeline and Challenges for EPIC-KITCHENS-100},
  author  = {Damen, Dima and Doughty, Hazel and Farinella, Giovanni Maria and Furnari, Antonino and Kazakos, Evangelos and Ma, Jian and Moltisanti, Davide and Munro, Jonathan and Perrett, Toby and Price, Will and Wray, Michael},
  journal = {International Journal of Computer Vision},
  volume  = {130},
  pages   = {33--55},
  year    = {2022}
}
```
