# AARL-ReID

**Anatomy-Aware Representation Learning with Orthogonal Residual Fusion for Person Re-Identification**

Authors: Madan Sharma, Nirbhay Kumar Tagore, Sachin Kumar.

This is a source-only release candidate for the revised manuscript, Applied Soft Computing, ASOC-D-26-16646. It provides the actual model modules, paired image/parsing transforms, loss functions, trainer, evaluation metrics, fixed-recipe configurations, parser adapter, and an independent public entry point. No datasets, person crops, parsing maps, pretrained weights, trained checkpoints, internal experiment logs, or private project history are included. Some dormant model components remain because the original model constructor and checkpoint format depend on them; they are not enabled by the frozen recipe. The public entry point is a new wrapper around the original implementation, not a claim to have independently reproduced every archived result.

## Architecture and inference

- Shared DINOv3 ViT-B/16, intermediate/final blocks 6 and 12 on a common 16×8 spatial grid (256×128 RGB input); final eight encoder blocks adapted.
- Frozen SCHP Pascal-Person-Part human parser: six foreground labels and background; predicted class confidence, not calibrated correctness.
- Confidence-weighted regional pooling, detached global conditioning, validity-masked aggregation.
- Sample-wise orthogonal residual, fixed validity-controlled scale 0.15, 2048-D retrieval, no re-ranking.
- **Full AARL requires semantic labels and confidence maps at both training and inference.** The cache can be precomputed; a new image requires parser execution if no cache exists. The global-only baseline does not need parsing. All-invalid maps implement the same-checkpoint global fallback, not a parser-free substitute for the full method.

## Environment and external assets

Python 3.10+, PyTorch and torchvision matched to the installed CUDA runtime. Archived main runs used PyTorch 2.6.0+cu124. Install compatible PyTorch/torchvision following their official instructions, then install `requirements.txt`. Run commands from this repository's root. Training expects a CUDA device; CPU inference is supported.

Obtain public DINOv3 source and ViT-B/16 LVD-1689M weights from https://github.com/facebookresearch/dinov3, and the SCHP source and Pascal-Person-Part weights from https://github.com/GoGoDuck912/Self-Correction-Human-Parsing. Supply their local paths explicitly. Their respective licenses and access terms apply. The full DINOv3 weight SHA-256 and source digest are in `configs/frozen_market_arms.json`; the reviewed SCHP weight digest and normalized Git blob hashes are in `tools/run_asoc_p34_schp_profile.py`. The archived SCHP source is a reviewed local variant, not necessarily identical to upstream. The upstream revision identifier for DINOv3 is not established by the archived digest alone. Exact source reproduction therefore requires the corresponding source snapshots. The default runner rejects mismatched source digests. `--allow-external-source-variant` explicitly permits source-version differences while retaining the pinned weight hashes; it records this qualification and is not an exact reproduction mode. No third-party source or weights are bundled.

Obtain benchmark datasets from their respective providers, in accordance with applicable terms. For Market use the official `bounding_box_train`, `query`, `bounding_box_test` layout. The additional partial/occluded protocols follow the original strict P39 code; e.g. `--dataset occludedreid --dataset-root /path/to/Occluded_REID`. For other benchmarks use the exact manuscript split, including an explicit JSON manifest if necessary (`train`, `query`, `gallery`: lists of relative image paths with `pid` and `camid`). Do not assume the generic loader reproduces a historical split automatically. The published manuscript and supplement specify the protocol and the distinction between training seeds and identity partitions.

## Usage

Run the source checks: `python -m pytest -q tests`. The commands below use POSIX shell syntax; on Windows use the corresponding local paths and PowerShell line continuation or one-line commands.

```bash
# Train one frozen-recipe arm, independently initialized from public DINOv3.
python run.py train --dataset market1501 --dataset-root /path/to/Market-1501-v15.09.15 \
  --dino-repo /path/to/dinov3 --dino-weights /path/to/dino.pth \
  --schp-root /path/to/SCHP --schp-weights /path/to/schp_pascal.pth \
  --arm fixed_orth --seed 2027 --output runs/market/2027/fixed_orth
```

Repeat with `--arm global_only` and `--arm fixed_nonorth` and separate output directories. The 60-epoch recipe uses atomic epoch saves; reinvoke the same training command to resume. Complete all matched arms before inspecting test scores. The global-only arm can omit SCHP arguments. For Market and Occluded-Duke use seeds 2027, 42, 3407 when reproducing the repeated experiments. The model constructor deliberately retains inactive modules for compatibility; the selected architecture is set by the archived recipe rather than the legacy backbone field.

```bash
# Evaluate a locally produced final checkpoint (including zero-shot transfer).
python run.py evaluate --dataset occludedreid --dataset-root /path/to/Occluded_REID \
  --dino-repo /path/to/dinov3 --dino-weights /path/to/dino.pth \
  --schp-root /path/to/SCHP --schp-weights /path/to/schp_pascal.pth \
  --checkpoint runs/market/2027/fixed_orth/final.pt \
  --output runs/transfer/occludedreid/2027/fixed_orth
```

The runner writes protocol, asset and result records. In-domain and transfer settings must remain separate. Native fused and same-checkpoint global descriptors are evaluated independently. The public wrapper does not execute the internal historical stage locks, full visualization suite, or every supplementary control; it exposes the core model and frozen-recipe training/evaluation pathway. Use trusted local checkpoint files only. Numerical reproduction may depend on source, hardware, cache provenance and software versions.

## Citation and licensing

Please cite the manuscript under its final bibliographic details when available. This repository is a release candidate for author approval. The repository owner must choose and add a license for the authors' code and verify any third-party obligations before public release. No license grant is implied by the candidate archive alone. DINOv3 and SCHP remain externally obtained dependencies.
