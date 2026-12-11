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

1.