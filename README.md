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

## Steps to run this project :
## Dataset Used

### SOCOFing Dataset

The dataset used in this project is the **SOCOFing (Sokoto Coventry Fingerprint Dataset)**, which is widely used for biometric recognition and fingerprint security research.

This dataset contains fingerprint images and is commonly used for:

- Fingerprint recognition
- Biometric spoofing analysis
- Deep learning-based biometric systems
- Security evaluation

For this project, the real fingerprint images were used as training data for both GAN and DCGAN.

---

## Project Structure

```bash
GAN_BIOMETRIC_PROJECT/
│
├── gan.py
├── dcgan.py
├── metrics.py
├── compare.py
├── gan_generator.pth
├── dcgan_generator.pth
├── comparison.csv
│
├── dataset/
│   └── real/
│       ├── img1.png
│       ├── img2.png
│       ├── img3.png
│       └── ...
│
└── outputs/
    ├── gan/
    └── dcgan/
```

---

## Technologies and Libraries Used

This project was implemented using:

- Python 3.10 / 3.11
- PyTorch
- TorchVision
- NumPy
- Pandas
- Pillow
- SciPy
- Scikit-Image
- Scikit-Learn
- pytorch-msssim

---

# Environment Setup

## Step 1: Install Python

Install Python 3.10 or Python 3.11.

Check Python installation:

```bash
python --version
```

---

## Step 2: Create Virtual Environment

Inside the project directory:

```bash
python -m venv venv
```

Activate virtual environment (Windows):

```bash
venv\Scripts\activate
```

---

## Step 3: Install Dependencies

Install all required libraries:

```bash
pip install torch torchvision torchaudio
pip install numpy pandas pillow scipy scikit-image scikit-learn pytorch-msssim
```

---

# Preparing the Dataset

Both `gan.py` and `dcgan.py` use PyTorch `ImageFolder()`.

So the dataset must be structured exactly like this:

```bash
dataset/
   real/
      img1.png
      img2.png
      img3.png
      ...
```

### Notes

- Images can be PNG / JPG / JPEG / BMP
- Images are automatically converted to grayscale
- Images are resized to 64×64

---

# Running the Project

The project execution is divided into training and evaluation phases.

---

## Step 1: Train Vanilla GAN

Run:

```bash
python gan.py
```

### What this does

This script:

- Loads SOCOFing fingerprint images
- Trains a fully connected Generator
- Trains a fully connected Discriminator
- Uses latent dimension = 100
- Batch size = 64
- Epochs = 20

### Output

Generated synthetic fingerprint images are saved in:

```bash
outputs/gan/
```

Final trained model:

```bash
gan_generator.pth
```

---

## Step 2: Train DCGAN

Run:

```bash
python dcgan.py
```

### What this does

This script trains a Deep Convolutional GAN using:

- Convolutional Generator
- Convolutional Discriminator
- Batch Normalization
- ConvTranspose2D layers
- Adam Optimizer
- LeakyReLU activations

DCGAN generally produces better texture preservation and spatial consistency than Vanilla GAN.

### Output

Generated images are saved in:

```bash
outputs/dcgan/
```

Final trained model:

```bash
dcgan_generator.pth
```

---

## Step 3: Verify Generated Outputs

After training, both folders should contain generated synthetic images.

```bash
outputs/
   gan/
      epoch_5_0.png
      epoch_5_1.png
      ...
   dcgan/
      epoch_5_0.png
      epoch_5_1.png
      ...
```

These are synthetic fingerprint biometric images generated by both architectures.

---

# Evaluation Phase

The next stage is evaluating GAN and DCGAN outputs.

---

## Step 4: Run Comparison Script

Run:

```bash
python compare.py
```

This script loads:

- Real SOCOFing fingerprint images
- GAN-generated images
- DCGAN-generated images

Then compares both architectures using multiple metrics.

---

# Evaluation Metrics Used

The project computes the following 12 metrics:

## 1. Structural Similarity Index (SSIM)
Measures structural similarity between real and generated images.

Higher value = better.

---

## 2. Multi-Scale SSIM (MS-SSIM)
Measures structural similarity across multiple image resolutions.

Higher value = better.

---

## 3. Inception Score (IS)
Measures image quality and diversity.

Higher value = better.

---

## 4. Fréchet Inception Distance (FID)
Measures distribution distance between real and generated images.

Lower value = better.

---

## 5. Sliced Wasserstein Distance (SWD)
Measures similarity between local patch distributions.

Lower value = better.

---

## 6. Normalized Hamming Distance
Measures binary structural similarity.

Lower value = better.

---

## 7. Pearson Correlation Coefficient
Measures similarity in intensity distributions.

Higher value = better.

---

## 8. Mean Hamming Distance (MHD)
Average Hamming distance across multiple samples.

Lower value = better.

---

## 9. Intersection over Union (IoU)
Measures shape overlap between binary masks.

Higher value = better.

---

## 10. Equal Error Rate (EER)
Measures false acceptance vs false rejection.

Lower value = better.

---

## 11. Half Total Error Rate (HTER)
Measures spoof detection reliability.

Lower value = better.

---

## 12. Area Under Curve (AUC)
Measures overall classification performance.

Higher value = better.

---

# Comparison Output

The comparison script prints a DataFrame like:

```bash
Metric      GAN      DCGAN
SSIM       0.42     0.63
MS-SSIM    0.71     0.84
IS         1.8      2.3
FID        145      88
SWD        0.29     0.18
...
```

Then saves results in:

```bash
comparison.csv
```

---

# Metric Interpretation

## Higher values are better for:

- SSIM
- MS-SSIM
- IS
- Pearson Correlation
- IoU
- AUC

## Lower values are better for:

- FID
- SWD
- Normalized Hamming Distance
- MHD
- EER
- HTER

---

# GPU Support

This project automatically detects CUDA availability.

To check GPU support:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

If output is:

```bash
True
```

Then GPU acceleration is active.

Otherwise, training runs on CPU.

---

# Conclusion

This project demonstrates a complete comparison between Vanilla GAN and DCGAN for biometric fingerprint synthesis using the SOCOFing dataset. By combining image similarity metrics, distribution-level metrics, and biometric-inspired evaluation techniques, it provides a structured framework for assessing the realism, diversity, and security implications of synthetic biometric generation.
