# Biometric Fingerprint Synthesis using GAN and DCGAN models

This project implements and compares Generative Adversarial Networks (GAN) and Deep Convolutional GANs (DCGAN) for synthetic fingerprint image generation using the SOCOFing dataset. It provides a complete end-to-end pipeline for training models, generating images, and evaluating them using a comprehensive set of 12 metrics.

---

## Overview

Biometric authentication systems, especially fingerprint-based systems, are widely used due to their uniqueness and reliability. With the advancement of deep learning, it has become possible to generate highly realistic synthetic biometric data, which introduces both opportunities (data augmentation) and risks (spoofing attacks).

In this project, I:
- Implement a baseline GAN and an improved DCGAN
- Train both models on real fingerprint images
- Generate synthetic fingerprint samples
- Evaluate performance using 12 different metrics
- Analyze both image quality and biometric security implications

---

## Models Implemented

### GAN (Baseline Model)
- Fully connected architecture
- Generator:
  - Input: 100-dimensional noise vector
  - Layers: 100 → 256 → 512 → 4096 → reshape to 64×64 image
  - Activation: ReLU + Tanh
- Discriminator:
  - Flattened image input
  - Layers: 4096 → 512 → 1
  - Activation: LeakyReLU + Sigmoid

**Limitation:** Does not preserve spatial structure, leading to lower-quality image generation.

---

### DCGAN (Improved Model)
- Convolution-based architecture
- Generator:
  - Input reshaped to (100,1,1)
  - Uses ConvTranspose2d layers for upsampling
  - Output: 64×64 grayscale image
- Discriminator:
  - Uses Conv2d layers for feature extraction
  - Learns hierarchical image features
- Enhancements:
  - Batch Normalization for stable training
  - LeakyReLU for better gradient flow

**Advantage:** Captures spatial dependencies and texture patterns effectively.

---

## Evaluation Metrics

This project evaluates performance using **12 metrics**, covering image quality, distribution similarity, and biometric/security impact.

### Image Quality Metrics
- SSIM (Structural Similarity Index)
- MS-SSIM (Multi-Scale SSIM)
- Inception Score (IS)

### Distribution Metrics
- FID (Fréchet Inception Distance)
- SWD (Sliced Wasserstein Distance)

### Biometric Similarity Metrics
- Hamming Distance
- Mean Hamming Distance (MHD)
- Pearson Correlation
- Intersection over Union (IoU)

### Classification / Security Metrics
- Equal Error Rate (EER)
- Half Total Error Rate (HTER)
- Area Under Curve (AUC)

---
