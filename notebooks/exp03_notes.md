# EXP-03 — Input Resolution Ablation: Results and Discussion

## 1. Objective

To investigate how input resolution affects the classification performance and training cost of MobileNetV3-Large and MobileNetV3-Small on CIFAR-10.

The experiment evaluated 128×128 and 160×160 input resolutions. The 224×224 results from EXP-02 were retained as the baseline.

## 2. Experimental Results

| Model | Resolution | Best Epoch | Validation Accuracy | Test Accuracy |
|---|---:|---:|---:|---:|
| MobileNetV3-Large | 224×224 | 10 | 96.32% | 95.77% |
| MobileNetV3-Large | 160×160 | 8 | 96.14% | 95.26% |
| MobileNetV3-Large | 128×128 | 10 | 95.44% | 94.75% |
| MobileNetV3-Small | 224×224 | 7 | 95.56% | 94.69% |
| MobileNetV3-Small | 160×160 | 9 | 95.00% | 94.02% |
| MobileNetV3-Small | 128×128 | 10 | 93.80% | 93.39% |

## 3. Average Epoch Time

Average epoch time was calculated using epochs 2–10 to reduce the influence of first-epoch initialization and warm-up overhead.

| Model | Resolution | Average Epoch Time |
|---|---:|---:|
| MobileNetV3-Large | 128×128 | 67.13 seconds |
| MobileNetV3-Large | 160×160 | 69.92 seconds |
| MobileNetV3-Small | 128×128 | 56.06 seconds |
| MobileNetV3-Small | 160×160 | 62.97 seconds |

These measurements include both training and validation.

## 4. Observations

1. Both MobileNetV3 architectures achieved their highest test accuracy at 224×224.
2. MobileNetV3-Large at 160×160 achieved 95.26% test accuracy, only 0.51 percentage points below its 224×224 baseline.
3. MobileNetV3-Small at 128×128 had the lowest measured average epoch time and the smallest parameter count.
4. Reducing input resolution did not change the number of model parameters.
5. The 160×160 configurations reached their best validation accuracy before the final epoch.
6. MobileNetV3-Large at 160×160 showed a slight divergence between training and validation performance after epoch 8.
7. Epoch time is affected by runtime conditions and should not be interpreted as direct inference latency.

## 5. Discussion

The results indicate that input resolution influences both classification performance and computational requirements. Reducing the input resolution from 224×224 to 160×160 resulted in a relatively small decrease in test accuracy for both MobileNetV3 architectures.

MobileNetV3-Large at 160×160 appears promising because it retained 95.26% test accuracy while reducing the number of input pixels by approximately 49% relative to 224×224.

MobileNetV3-Small at 128×128 offers a different trade-off, with fewer parameters and the lowest measured epoch time, but its test accuracy was 93.39%.

The measured epoch times suggest that smaller input dimensions can reduce training and validation time. However, further controlled benchmarking is necessary because GPU utilization, data loading and system conditions can influence these measurements.

## 6. Limitations

- The results are based on a single random seed.
- CIFAR-10 images have an original resolution of 32×32 pixels. Upscaling does not introduce additional image information.
- Training epoch time is not equivalent to inference latency.
- The measurements were performed on an NVIDIA RTX 4060 Laptop GPU and do not establish performance on Android or other edge devices.
- No FLOPs, MACs, or peak inference memory comparisons were performed in this experiment.

## 7. Conclusion

The experiment demonstrates that input resolution is an important factor in evaluating lightweight CNN architectures. MobileNetV3-Large at 160×160 achieved a promising balance between classification accuracy and input size, while MobileNetV3-Small at 128×128 offered the lowest measured training and validation time.

These findings motivate a subsequent inference-efficiency experiment involving computational complexity, batch-one latency, memory consumption and model size, followed by deployment evaluation on actual edge hardware.