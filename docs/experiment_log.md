## EXP-01: MobileNetV3 Architecture and GPU Inference Benchmark

**Status:** Completed

**Hardware:** NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)

**Software:** Windows 11, Python 3.11.9, PyTorch 2.5.1+cu121

### Objective

To inspect and benchmark MobileNetV2, MobileNetV3-Large, MobileNetV3-Small and ResNet18 using GPU inference with an input resolution of 224 × 224 and batch size 1.

### Experimental Results

| Model | Parameters | Weight Size (MB) | Median Latency (ms) | Peak GPU Memory (MB) |
|---|---:|---:|---:|---:|
| MobileNetV2 | 3,504,872 | 13.50 | 6.96 | 32.23 |
| MobileNetV3-Large | 5,483,032 | 21.01 | 8.19 | 36.68 |
| MobileNetV3-Small | 2,542,856 | 9.75 | 7.08 | 22.12 |
| ResNet18 | 11,689,512 | 44.63 | 2.14 | 63.85 |

### Key Observations

1. MobileNetV3-Small has the lowest parameter count and model tensor size among the four evaluated architectures.
2. MobileNetV3-Small has approximately 53.6% fewer parameters than MobileNetV3-Large.
3. ResNet18 achieves the lowest measured GPU inference latency despite having the highest parameter count.
4. MobileNetV2 and MobileNetV3-Small exhibit similar inference latency despite their difference in parameter count.
5. The results demonstrate that model parameter count alone cannot predict actual GPU inference latency.

### Limitations

- Accuracy was not evaluated.
- Experiments used randomly generated input tensors rather than a validation dataset.
- Measurements were collected on an RTX 4060 Laptop GPU and do not represent mobile CPU inference.
- The experiment uses pretrained torchvision implementations rather than independently reproducing the original paper's training procedure.
- Results may vary with GPU load, software versions, precision and inference backend.

### Conclusion

EXP-01 successfully established a baseline for architecture complexity, model tensor size, GPU inference latency and allocated GPU memory. The results motivate further investigation into the relationship between theoretical model efficiency and actual hardware performance.

### Next Steps

- EXP-02: Evaluate classification accuracy using a real image dataset.
- EXP-03: Compare inference performance across different batch sizes.
- EXP-04: Investigate CPU inference and model quantisation for Edge AI deployment.