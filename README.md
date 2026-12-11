# EdgeVision-Lab

**An Experimental Research Project on Efficient Deep Learning Models for Edge and Mobile Vision Applications**

EdgeVision-Lab is a hands-on research project focused on understanding, benchmarking, training, and optimizing deep learning models for resource-constrained devices, particularly smartphones and edge computing platforms.

The project investigates lightweight Convolutional Neural Networks (CNNs), model efficiency, image classification performance, and deployment-oriented optimization techniques.

The long-term objective is to study the trade-offs between model accuracy, computational complexity, inference latency, memory consumption, and energy efficiency for practical Edge AI applications.

---

## Research Objectives

- Understand and implement modern deep learning architectures.
- Benchmark lightweight CNN architectures using consistent experimental settings.
- Evaluate image classification performance on standard datasets.
- Investigate the impact of input image resolution on model accuracy and computational requirements.
- Explore model optimization techniques such as quantization, pruning, and knowledge distillation.
- Deploy optimized deep learning models on Android and edge devices.
- Evaluate real-world inference performance, memory requirements, and energy consumption.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Computer Vision | Torchvision |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Configuration | YAML |
| Development Environment | VS Code |
| Experimentation | Local GPU, Google Colab |
| Version Control | Git and GitHub |
| Target Deployment | Android and Edge Devices |

---

## Hardware Environment

Experiments are initially conducted on a local Windows development machine.

| Component | Specification |
|---|---|
| Operating System | Windows 11 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |
| GPU Memory | 8 GB |
| Python | 3.11.9 |
| PyTorch | 2.5.1+cu121 |
| CUDA Runtime | 12.1 |
| Mixed Precision | Enabled during EXP-02 |

*Note: Results obtained on this hardware should not be interpreted as mobile-device performance.*

---

# Experiments

## EXP-01: CNN Architecture Benchmarking

**Objective:** Benchmark different CNN architectures and understand their model complexity, storage requirements, inference latency, and GPU memory consumption.

### Architectures Evaluated

- MobileNetV2
- MobileNetV3-Large
- MobileNetV3-Small
- ResNet18

### Experimental Configuration

| Parameter | Value |
|---|---|
| Input Resolution | 224 × 224 |
| Batch Size | 1 |
| Device | NVIDIA RTX 4060 Laptop GPU |
| Evaluation | Inference benchmarking |
| Input | Random input tensors |
| Model Weights | Pretrained torchvision weights |

### Results

| Model | Parameters | State Dict Size | Median Latency | Peak GPU Memory |
|---|---:|---:|---:|---:|
| MobileNetV2 | 3,504,872 | 13.50 MB | 6.96 ms | 32.23 MB |
| MobileNetV3-Large | 5,483,032 | 21.01 MB | 8.19 ms | 36.68 MB |
| MobileNetV3-Small | 2,542,856 | 9.75 MB | 7.08 ms | 22.12 MB |
| ResNet18 | 11,689,512 | 44.63 MB | 2.14 ms | 63.85 MB |

### Observations

- MobileNetV3-Small has the lowest parameter count and model storage size among the evaluated architectures.
- ResNet18 achieved the lowest measured inference latency on the RTX 4060 GPU.
- MobileNetV3-Small demonstrated lower peak GPU memory allocation than the other models.
- Parameter count alone does not determine inference speed. Hardware characteristics and operator implementations also influence performance.

**Experiment Status:** Completed.

*Limitation: EXP-01 uses random inputs and measures model inference performance. It does not evaluate classification accuracy or reproduce the original papers' complete experimental procedures.*

---

## EXP-02: CIFAR-10 Image Classification and Accuracy Evaluation

**Objective:** Evaluate the classification performance of different CNN architectures using transfer learning on the CIFAR-10 dataset.

### Dataset

CIFAR-10 contains 60,000 colour images belonging to 10 different classes.

| Dataset Split | Number of Images |
|---|---:|
| Training | 45,000 |
| Validation | 5,000 |
| Testing | 10,000 |
| Total | 60,000 |

The original CIFAR-10 images have a resolution of 32 × 32 pixels.

For this experiment, images were resized to 224 × 224 to use ImageNet-pretrained torchvision architectures.

### Classes

1. Airplane
2. Automobile
3. Bird
4. Cat
5. Deer
6. Dog
7. Frog
8. Horse
9. Ship
10. Truck

### Architectures Evaluated

- MobileNetV2
- MobileNetV3-Large
- MobileNetV3-Small
- ResNet18

### Experimental Configuration

| Parameter | Value |
|---|---|
| Dataset | CIFAR-10 |
| Input Resolution | 224 × 224 |
| Training Images | 45,000 |
| Validation Images | 5,000 |
| Test Images | 10,000 |
| Batch Size | 32 |
| Epochs | 10 |
| Optimizer | AdamW |
| Learning Rate | 0.0001 |
| Weight Decay | 0.0001 |
| Random Seed | 42 |
| Validation Split | 10% |
| Loss Function | Cross Entropy |
| Mixed Precision | Enabled |
| Hardware | NVIDIA RTX 4060 Laptop GPU |

### Training Methodology

This experiment uses transfer learning with ImageNet-pretrained torchvision models.

The final classification layers are modified to support the 10 CIFAR-10 classes. All model weights are fine-tuned during training.

Training data augmentation includes:

- Random cropping with padding.
- Random horizontal flipping.
- Resizing to 224 × 224.
- ImageNet normalization.

Validation and test images use deterministic preprocessing without training augmentation.

AdamW is used as the optimizer, with a learning rate of 0.0001 and weight decay of 0.0001.

The best model checkpoint is selected using validation accuracy. The selected checkpoint is subsequently evaluated on the test dataset.

### EXP-02 Final Results

| Model | Best Epoch | Best Validation Accuracy | Test Loss | Test Accuracy | Parameters |
|---|---:|---:|---:|---:|---:|
| MobileNetV2 | 10 | 95.54% | 0.190874 | 94.62% | 2,236,682 |
| MobileNetV3-Large | 10 | 96.32% | 0.160177 | **95.77%** | 4,214,842 |
| MobileNetV3-Small | 7 | 95.56% | 0.159896 | 94.69% | **1,528,106** |
| ResNet18 | 7 | 95.58% | 0.188853 | 94.47% | 11,181,642 |

### Results Visualization

The experiment generates training and evaluation visualizations, including:

- Training loss curves.
- Validation accuracy curves.
- Model-wise training history.
- Classification results.
- Confusion matrices and prediction outputs, where generated.

### Key Observations

**1. MobileNetV3-Large achieved the highest classification accuracy.**

It obtained 95.77% test accuracy and 96.32% validation accuracy.

**2. MobileNetV3-Small achieved the lowest parameter count.**

It contains approximately 1.53 million parameters and achieved 94.69% test accuracy.

**3. ResNet18 contains significantly more parameters.**

Despite having approximately 11.18 million parameters, it achieved 94.47% test accuracy, lower than the three MobileNet architectures in this experiment.

**4. Lightweight architectures demonstrate promising accuracy-efficiency trade-offs.**

MobileNetV3-Small achieved test accuracy close to MobileNetV2 and MobileNetV3-Large with substantially fewer parameters.

### Preliminary Conclusion

Among the evaluated architectures, MobileNetV3-Large achieved the highest classification accuracy, while MobileNetV3-Small provided the most compact architecture by parameter count.

These findings provide a baseline for investigating lightweight deep learning architectures for mobile and edge applications.

**Experiment Status:** Completed.

*Note: The parameter counts in EXP-01 and EXP-02 differ because EXP-01 benchmarks the original pretrained classification models, whereas EXP-02 replaces the original classification heads with 10-class CIFAR-10 heads.*

---

# Repository Structure

```text
EdgeVision-Lab/
│
├── configs/
│   └── exp02.yaml
│
├── data/
│   └── cifar-10-batches-py/
│
├── experiments/
│   ├── exp01_model_benchmark.py
│   └── exp02_cifar10_classification.py
│
├── results/
│   ├── exp01/
│   │
│   └── exp02/
│       ├── checkpoints/
│       ├── metrics/
│       ├── plots/
│       └── predictions/
│
├── src/
│   ├── model_registry.py
│   ├── dataset.py
│   ├── classification.py
│   └── training.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

*The structure above represents the main project organization. Additional files may be added as experiments evolve. Dataset files, checkpoints, and virtual environments are excluded from Git where appropriate.*

---

# Getting Started

## 1. Clone the Repository

```bash
git clone https://github.com/dinesh9862/edgevision-lab.git
cd edgevision-lab
```

## 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

## 3. Install Dependencies

```bash
pip install -r requirements.txt
```

For GPU training, install a PyTorch build compatible with your NVIDIA driver and CUDA environment. Refer to the official PyTorch installation instructions.

## 4. Run EXP-02

Ensure that the CIFAR-10 dataset is available in the configured data directory.

```bash
python -m experiments.exp02_cifar10_classification
```

Experiment settings can be modified through:

```text
configs/exp02.yaml
```

---

# Research Roadmap

The following experiments are planned to extend the current work towards practical Edge AI deployment.

| Experiment | Research Focus | Status |
|---|---|---|
| EXP-01 | CNN Architecture Benchmarking | Completed |
| EXP-02 | CIFAR-10 Classification | Completed |
| EXP-03 | Input Resolution Ablation | Completed |
| EXP-04 | Model Optimization and Quantization | Planned |
| EXP-05 | Android Model Deployment | Planned |
| EXP-06 | Real-Device Performance Evaluation | Planned |


## EXP-03 — Input Resolution Ablation

### Objective

Investigate how input resolution affects classification accuracy and training cost for MobileNetV3-Large and MobileNetV3-Small on CIFAR-10.

The experiment compares 128×128 and 160×160 input resolutions against the 224×224 baseline established in EXP-02.

### Experimental Results

| Model | Resolution | Best Epoch | Validation Accuracy | Test Accuracy |
|---|---:|---:|---:|---:|
| MobileNetV3-Large | 224×224 | 10 | 96.32% | 95.77% |
| MobileNetV3-Large | 160×160 | 8 | 96.14% | 95.26% |
| MobileNetV3-Large | 128×128 | 10 | 95.44% | 94.75% |
| MobileNetV3-Small | 224×224 | 7 | 95.56% | 94.69% |
| MobileNetV3-Small | 160×160 | 9 | 95.00% | 94.02% |
| MobileNetV3-Small | 128×128 | 10 | 93.80% | 93.39% |

### Average Epoch Time

Average calculated over epochs 2–10 to reduce first-epoch initialization and warm-up effects.

| Model | Resolution | Average Epoch Time |
|---|---:|---:|
| MobileNetV3-Large | 128×128 | 67.13 seconds |
| MobileNetV3-Large | 160×160 | 69.92 seconds |
| MobileNetV3-Small | 128×128 | 56.06 seconds |
| MobileNetV3-Small | 160×160 | 62.97 seconds |

*Note: Epoch time includes training and validation. It is not equivalent to inference latency.*

### Key Observations

1. Both architectures achieved their highest test accuracy at 224×224.
2. MobileNetV3-Large at 160×160 achieved 95.26% test accuracy, a decrease of only 0.51 percentage points compared with its 224×224 baseline.
3. MobileNetV3-Small at 128×128 achieved the lowest measured average epoch time and has the smallest parameter count among the tested configurations.
4. Changing input resolution does not change the number of model parameters.
5. MobileNetV3-Large at 160×160 showed a slight divergence between training and validation performance after epoch 8.
6. Training time alone cannot establish edge inference efficiency.

### Discussion

Reducing input resolution can provide a useful trade-off between classification accuracy and computational requirements.

MobileNetV3-Large at 160×160 is a promising configuration, retaining 95.26% test accuracy while reducing the input pixel count by approximately 49% compared with 224×224.

MobileNetV3-Small at 128×128 provides a more compact alternative, with 93.39% test accuracy and the lowest measured average epoch time.

These results are preliminary because the experiments use a single random seed and were conducted on an NVIDIA RTX 4060 Laptop GPU. They do not establish performance on actual mobile or edge hardware.

### Limitations

- Results are based on a single random seed.
- CIFAR-10 images have an original resolution of 32×32 pixels; upscaling does not add new image information.
- Epoch time is not inference latency.
- No FLOPs, MACs, or peak inference memory comparisons were performed.
- Android and other edge-device deployment evaluations remain future work.

## EXP-04 — Computational Complexity and Inference Efficiency Benchmarking

The next experiment will investigate:
- FLOPs and MACs.
- Batch-one CPU and GPU inference latency.
- Peak inference memory consumption.
- Model file size.
- Throughput.

Subsequent experiments will investigate model export and deployment on actual edge hardware.

## EXP-05: Model Optimization

Investigate optimization techniques for resource-constrained devices.

Proposed techniques:

- FP32, FP16 and INT8 quantization.
- Structured and unstructured pruning.
- Knowledge distillation.
- Model size and latency optimization.

## EXP-06: Android Deployment

Deploy selected trained models in an Android application.

Potential technologies:

- Kotlin
- LiteRT / TensorFlow Lite
- ONNX Runtime Mobile
- PyTorch ExecuTorch

## EXP-07: Real-Device Evaluation

Evaluate the performance of optimized models on physical mobile and edge devices.

Metrics:

- Classification accuracy.
- Inference latency.
- Peak memory consumption.
- Model storage size.
- Energy consumption.
- Thermal behaviour.

---

# Research Direction

The long-term research direction is focused on:

**Efficient Deep Learning Models and Practical Edge AI Deployment for Resource-Constrained Mobile Devices.**

The project aims to explore how lightweight neural architectures, model compression, and deployment optimization can enable efficient offline inference on mobile and edge platforms.

---

# References

1. Sandler, M. et al. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR.
2. Howard, A. et al. (2019). *Searching for MobileNetV3*. ICCV.
3. He, K. et al. (2016). *Deep Residual Learning for Image Recognition*. CVPR.
4. Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images*. Technical Report.

---

## Author

**Dinesh N**

Research Interests:

- Edge AI and Edge Computing
- Efficient Deep Learning
- Lightweight Neural Network Architectures
- Mobile Computer Vision
- On-Device Machine Learning

GitHub: https://github.com/dinesh9862

---

*This repository is an ongoing experimental research project. Results and implementations will be updated as new experiments are completed.*