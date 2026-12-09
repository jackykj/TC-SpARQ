# TC-SpARQ: Target-Conditioned Spatial Audio Reasoning in Multi-Event Scenes

This repository contains the official implementation of SMOSS-Audio.

## Overview

TC-SpARQ is a binaural question-answering benchmark for target-conditioned spatial reasoning in multi-event scenes. It covers 12 static and dynamic QA types, absent-event queries, and held-out three-interferer mixtures.

SMOSS-Audio augments MOSS-Audio with an event-conditioned spatial encoder using Evidence-Aware FiLM (EA-FiLM). An attention-based spatial adapter converts frame-level spatial representations into four spatial tokens for the language model.

## Dataset

The TC-SpARQ dataset will be released once its preparation and validation are complete. Download links and usage instructions will be provided here.

This initial release contains source code only. Benchmark data and trained checkpoints are not included.

## Installation

The original experiments used Python 3.12, PyTorch 2.9.1, CUDA 12.8, and Transformers 4.57.1.

```bash
python -m pip install torch==2.9.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Training and Evaluation

SMOSS-Audio uses a frozen pretrained spatial encoder and updates only the spatial adapter and decoder LoRA parameters during QA training.

- [Evaluation metrics](docs/metrics.md)

## Main Results

Task-macro QA accuracy (%):

| Model | Test | Test-3Intf | ESC-50 unseen events |
|---|---:|---:|---:|
| SMOSS-Audio | 77.18 | 63.74 | 68.67 |

## Citation

```bibtex
@inproceedings{chen2027tcsparq,
  title     = {Target-Conditioned Spatial Audio Reasoning in Multi-Event Scenes},
  author    = {Chen, Yongqiang and Chang, Peiwei and Cheng, Yuelan and Chen, Yaru and Gao, Liting and Zhao, Junqi and Xie, Wei and Zhu, Xiatian and Wang, Wenwu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

Our implementation builds on [MOSS-Audio](https://github.com/OpenMOSS/MOSS-Audio) and [CLAP](https://huggingface.co/laion/clap-htsat-unfused). The unseen-event evaluation uses [ESC-50](https://github.com/karolpiczak/ESC-50).