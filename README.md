
# EdgeVision-Lab

**Efficient Deep Learning for Edge and Mobile Vision**

## Overview

EdgeVision-Lab is a research-oriented repository
for reproducing, benchmarking and analysing
efficient CNN architectures for resource-constrained
devices.

The initial study focuses on the research paper:

Searching for MobileNetV3 (ICCV 2019)

## Research Objectives

1. Understand efficient CNN architectures.
2. Reproduce MobileNetV3 architecture.
3. Compare MobileNetV2 and MobileNetV3.
4. Measure model parameters and inference latency.
5. Investigate model optimisation for Edge AI.

## Hardware

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- VRAM: 8 GB
- RAM: 16 GB
- OS: Ubuntu Linux

## Software

- Python
- PyTorch
- Torchvision
- CUDA
- VS Code

## Repository Structure

- configs: experiment configurations
- docs: paper notes and research documentation
- src: reusable implementation
- experiments: experiment execution scripts
- results: experimental outputs
- notebooks: analysis and visualisation

## Experiment 01

### Architecture Benchmark

Objective:

Inspect and compare the following pretrained models:

- MobileNetV2
- MobileNetV3-Large
- MobileNetV3-Small
- ResNet18

### Metrics

- Total parameters
- Trainable parameters
- State dictionary tensor size
- GPU inference latency
- Peak GPU memory

### Execution

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Run:

```bash
python experiments/exp01_architecture_benchmark.py
```

### Results

Results will be saved in:

results/exp01/metrics/

Architecture information will be saved in:

results/exp01/architecture/

Hardware and software information will be saved in:

results/exp01/environment/

### Research Paper

Howard et al. (2019).

Searching for MobileNetV3.

IEEE/CVF International Conference on
Computer Vision (ICCV).

https://arxiv.org/abs/1905.02244

## Research Status

- [x] Repository structure
- [ ] Experiment 01 architecture benchmark
- [ ] Experiment 02 baseline comparison
- [ ] Experiment 03 CIFAR-10
- [ ] Experiment 04 ablation study
- [ ] Experiment 05 mobile deployment
