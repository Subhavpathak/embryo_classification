# 🧬 Human Embryo Time-Lapse Classification

## 📌 Project Overview
This repository contains an end-to-end pipeline for **Multiclass Image Classification** of human embryos from time-lapse videos. The project aims to predict the specific developmental phases of embryos across 16 different biological stages. 

The core of this work focuses on overcoming extreme class imbalance and enforcing temporal coherence during predictions by using a novel **Hybrid Loss Function** (Weighted Cross-Entropy + Ordinal Phase Distance).

## ✨ Key Features
- **Robust Data Pipeline**: Handles specific file path structures, CSV annotation parsing, and corrupt/truncated image handling.
- **Video-Wise Splitting**: Ensures no data leakage between training, validation, and test sets by splitting purely based on video IDs.
- **Unified Training Framework**: Easily switch between 5 state-of-the-art transfer learning architectures with a single function.
- **Custom Hybrid Loss Function**: Combines class weight balancing and ordinal distance penalty to biologically ground model predictions.
- **Weighted Oversampling**: Handles extreme class imbalance using PyTorch's `WeightedRandomSampler` and Effective Number of Samples weighting.
- **Early Stopping & Parameter Freezing**: Operates under strict compute constraints by freezing cumulative parameter thresholds and utilizing Early Stopping mechanisms.

## 💾 Dataset
The project utilizes the [Human Embryo Dataset](https://www.kaggle.com/datasets/abhishekbuddiga06/embryo-dataset).

**Classes (16 Developmental Phases):**
`tPB2`, `tPNa`, `tPNf`, `t2`, `t3`, `t4`, `t5`, `t6`, `t7`, `t8`, `t9+`, `tM`, `tSB`, `tB`, `tEB`, `tHB`

*Note: Classes are ranked based on their chronological biological timeline (0 to 15) to accurately calculate ordinal distance loss boundaries.*

## 🧠 Architectures Supported
The following pre-trained models are integrated via PyTorch's `torchvision.models` and optimized exclusively via Transfer Learning:
- **MobileNetV1**
- **MobileNetV2**
- **InceptionV3**
- **VGG16**
- **VGG19**

## 📉 Custom Loss Function
To ensure biological relevance in predictions, the model uses a combined evaluation structure:

**Total Loss** = `L_WCE` + `λ · L_ord`

1. **Weighted Cross-Entropy (`L_WCE`)**: 
   Standard cross-entropy scaled by class weights calculated using the *Effective Number of Samples* method. This prevents the model from ignoring challenging minority classes (class frequencies range from 19 to 17,000+).
2. **Ordinal Phase Distance Loss (`L_ord`)**:
   A custom differentiable loss component that heavily penalizes predictions based on their true biological chronological distance. For example, predicting phase 1 when the truth is phase 12 incurs a ~30x larger penalty than predicting phase 1 when the truth is phase 3.

## ⚙️ Methodology & Pipeline
1. **Data Preparation**: Extracts frame indexes parsing from filename runs and annotating phase labels from related CSV files.
2. **Train/Val/Test Split**: Split by video directory mapping, isolating frames entirely out of testing sets guaranteeing purely agnostic outcomes.
3. **DataLoaders**: Custom PyTorch Dataset class designed to bypass corrupted/truncated images automatically. Data augmentation applied concurrently (Flips, Rotations, Color Jitters).
4. **Training**: Adam optimizer setup, unified configuration mapping, automated training scripts.
5. **Evaluation**: Comprehensive classification metrics featuring accuracy score logs, precision-recall breakdowns, and detailed Heatmap Confusion Matrices evaluating specific temporal drift predictions.

## 🚀 Usage & Setup
1. **Prerequisites**: Make sure to have a functional GPU computing space setup (e.g. Kaggle, Colab, Local NVIDIA GPU).
2. Install the necessary dependencies:
   ```bash
   pip install torch torchvision torchaudio torchsummary pandas numpy matplotlib seaborn scikit-learn
   ```
3. Update the dataset directory pointers configured natively inside the notebook for `IMAGE_DIR` and `ANNOT_DIR`.
4. Define parameters natively (`BATCH_SIZE`, `LR`, `LAMBDA_ORD`).
5. Execute the notebook chronologically.

## 📊 Evaluation Results
Once the model iterates successfully across the architectures, it will graph and output:
- Extrapolated trainable parameter distribution charts per architecture selection.
- Train vs Val performance tracked against combined cross-entropy loss gradients.
- Terminal-friendly breakdown comparing specific phase performance constraints per algorithm.
