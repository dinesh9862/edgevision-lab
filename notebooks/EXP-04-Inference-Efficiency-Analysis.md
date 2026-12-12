# EXP-04 — Computational Complexity and Inference Efficiency Benchmarking

## 1. Objective

The objective of EXP-04 is to evaluate the computational complexity and inference efficiency of MobileNetV3-Large and MobileNetV3-Small across three input resolutions: 224×224, 160×160 and 128×128.

The experiment investigates MACs, FLOPs, CPU and GPU batch-one inference latency, GPU memory allocation, throughput and model checkpoint size.

## 2. Experimental Configuration

- Models: MobileNetV3-Large and MobileNetV3-Small
- Input resolutions: 224×224, 160×160 and 128×128
- Batch size: 1
- Precision: FP32
- Warm-up iterations: 50
- Measured iterations: 200
- CPU threads: 4
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- Benchmarking framework: PyTorch
- Computational profiling: THOP
- Memory monitoring: psutil and PyTorch CUDA memory statistics

## 3. Results

| Model | Resolution | Test Accuracy | MACs (G) | FLOPs (G) | CPU Median (ms) | GPU Median (ms) |
|---|---:|---:|---:|---:|---:|---:|
| MobileNetV3-Large | 224 | 95.77% | 0.2336 | 0.4671 | 10.2637 | 5.6765 |
| MobileNetV3-Large | 160 | 95.26% | 0.1205 | 0.2410 | 9.0403 | 5.4687 |
| MobileNetV3-Large | 128 | 94.75% | 0.0781 | 0.1562 | 8.3398 | 5.0196 |
| MobileNetV3-Small | 224 | 94.69% | 0.0615 | 0.1229 | 6.5882 | 4.5373 |
| MobileNetV3-Small | 160 | 94.02% | 0.0319 | 0.0638 | 4.8069 | 4.4795 |
| MobileNetV3-Small | 128 | 93.39% | 0.0208 | 0.0416 | 4.0576 | 4.4908 |

## 4. GPU Memory Results

| Model | Resolution | Peak Allocated (MB) | Peak Increase (MB) | Peak Reserved (MB) |
|---|---:|---:|---:|---:|
| MobileNetV3-Large | 224 | 31.94 | 6.89 | 38 |
| MobileNetV3-Large | 160 | 28.28 | 3.52 | 36 |
| MobileNetV3-Large | 128 | 26.91 | 2.25 | 36 |
| MobileNetV3-Small | 224 | 16.63 | 1.91 | 28 |
| MobileNetV3-Small | 160 | 15.46 | 1.02 | 26 |
| MobileNetV3-Small | 128 | 15.33 | 1.01 | 26 |

## 5. Model Size

MobileNetV3-Large has a checkpoint size of approximately 16.28 MB and a state dictionary size of 16.17 MB.

MobileNetV3-Small has a checkpoint size of approximately 5.96 MB and a state dictionary size of 5.88 MB.

The checkpoint sizes remain nearly unchanged across input resolutions because the model architecture and parameter count are unchanged.

## 6. Observations

1. Reducing input resolution from 224×224 to 128×128 reduces MACs by approximately 66% for both MobileNetV3 variants.
2. CPU inference latency improves consistently as input resolution decreases.
3. MobileNetV3-Small at 128×128 achieves the lowest CPU median latency of approximately 4.06 ms.
4. GPU inference latency does not scale proportionally with MAC reduction, particularly for MobileNetV3-Small.
5. MobileNetV3-Small exhibits lower GPU memory allocation and checkpoint size than MobileNetV3-Large.
6. MobileNetV3-Large at 160×160 achieves a promising accuracy-computational complexity trade-off, retaining 95.26% test accuracy with approximately 48.4% fewer MACs than the 224×224 configuration.

## 7. Discussion

The results demonstrate that reducing input resolution can substantially reduce computational complexity and improve CPU inference latency.

However, GPU inference latency does not necessarily improve in proportion to computational reduction. This suggests that inference performance is influenced by factors beyond MACs, including kernel execution overhead, memory access and hardware utilization.

The results also indicate that MobileNetV3-Small is computationally attractive for resource-constrained environments. MobileNetV3-Large at 160×160 is a promising alternative when maintaining higher classification accuracy is important.

## 8. Limitations

1. Measurements were collected on a laptop CPU and NVIDIA RTX 4060 GPU, not on a representative Android or embedded edge device.
2. CPU memory measurements represent approximate Python process RSS and may not capture short-lived allocation peaks.
3. GPU event-based latency and CPU wall-clock latency have different measurement boundaries.
4. THOP provides estimated MACs and FLOPs based on supported operations.
5. Throughput is calculated as the reciprocal of median batch-one latency, rather than measured using sustained concurrent workloads.
6. Only one seed and one benchmark environment were used.
7. FP32 inference was evaluated; quantized and mixed-precision deployment remains future work.

## 9. Conclusion

EXP-04 evaluated the computational complexity and inference efficiency of MobileNetV3-Large and MobileNetV3-Small at three input resolutions.

The results show that lower input resolutions reduce computational complexity and improve CPU inference latency. MobileNetV3-Small at 128×128 offers the lowest computational cost and CPU latency, while MobileNetV3-Large at 160×160 provides a promising balance between classification accuracy and computational complexity.

These findings motivate further investigation into quantization, Android deployment, on-device latency, memory profiling and energy consumption for practical Edge AI applications.

## 10. Future Work

- Benchmark models on Android devices.
- Convert models to TensorFlow Lite or ONNX.
- Evaluate INT8 post-training quantization.
- Measure real device inference latency and energy consumption.
- Compare CPU, GPU and mobile NPU execution.
- Repeat experiments with multiple random seeds.
- Investigate accuracy-efficiency trade-offs under low-memory deployment constraints.