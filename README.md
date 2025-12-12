# Deep Detect: Audio Deepfake Detection using XLSR

  

## Overview

**Deep Detect** is a robust deep learning solution designed to distinguish between real and synthetic (spoofed/fake) audio. This project utilizes the **Wav2Vec2-XLS-R-300M** architecture as a backbone to extract rich acoustic features, followed by a custom classification head to perform binary classification.

The model employs a two-stage training strategy (Base Training + Validation Fine-Tuning) and utilizes advanced threshold optimization to achieve high precision in detecting deepfake audio.

## 🚀 Key Features

  * **Pre-trained Backbone:** Uses Meta's `wav2vec2-xls-r-300m` for state-of-the-art acoustic feature extraction.
  * **Custom Classification Head:** An MLP (Multi-Layer Perceptron) with Dropout and ReLU activation for binary classification.
  * **Attention-Mask Pooling:** Implements specific pooling strategies to handle variable-length audio inputs effectively.
  * **Two-Stage Training:**
    1.  **Initial Training:** 10 epochs on the training set.
    2.  **Fine-Tuning:** 3-7 epochs on the validation set with a reduced learning rate to adapt to challenge-specific characteristics.
  * **Threshold Optimization:** Analyzes validation probability distributions to calculate the optimal decision boundary (e.g., using Youden's Index) rather than a default 0.5 threshold.
  * **Automatic Preprocessing:** Handles MP3 to WAV conversion, resampling to 16kHz, mono conversion, and padding/truncation.

## 📊 Performance

Based on validation set analysis:

  * **Accuracy:** \~99.84%
  * **F1-Score:** \~99.82%
  * **ROC-AUC:** \~0.9998
  * **Optimal Decision Threshold:** 0.9796

## 🛠️ Architecture

1.  **Input:** Raw Audio Waveform (16kHz).
2.  **Backbone:** XLSR (Wav2Vec2) with frozen Convolutional Feature Extractor layers to prevent overfitting on low-level features.
3.  **Pooling:** Weighted mean pooling using the attention mask.
4.  **Classifier:**
      * Linear (1024 -\> 512) -\> ReLU -\> Dropout (0.3)
      * Linear (512 -\> 128) -\> ReLU -\> Dropout (0.3)
      * Linear (128 -\> 2) [Real, Fake]

## 📦 Installation & Requirements

1.  Clone the repository.
2.  Install the required dependencies:

<!-- end list -->

```bash
pip install torch torchaudio transformers librosa pandas numpy matplotlib seaborn scikit-learn tqdm soundfile
```

*Note: A GPU (CUDA) is highly recommended for training.*

## 📂 Data Structure

The code expects the dataset to be organized in the following structure. **Note:** You must update the path variables in the notebook (`TRAIN_REAL_DIR`, etc.) to point to your local data.

```
dataset/
├── training/
│   ├── real/  (contains .wav or .mp3 files)
│   └── fake/  (contains .wav or .mp3 files)
├── testing/
│   ├── real/
│   └── fake/
└── holdout/   (optional, for final submission)
```

## ⚙️ Usage

The project is structured as a Jupyter Notebook (`Submission_code.ipynb`). The workflow consists of the following steps:

### 1\. Preprocessing

The notebook includes a helper function to convert MP3 files to WAV format, ensuring compatibility with `torchaudio`.

### 2\. Training

Run the training cells to fine-tune the model.

  * **Hyperparameters:**
      * Batch Size: 8
      * Learning Rate: 1e-4 (Initial), 1e-5 (Fine-tuning)
      * Optimizer: AdamW with Weight Decay
      * Scheduler: ReduceLROnPlateau
      * Mixed Precision (AMP): Enabled

### 3\. Threshold Optimization

After training, the `ThresholdOptimizer` class analyzes the validation set. It generates visualizations (Histograms, Violin Plots, ROC Curves) to determine the best probability threshold for classifying an audio clip as "Fake."

### 4\. Inference / Submission

The final cells generate predictions on a holdout dataset using the optimized threshold and save the results to a CSV file.

## 📈 Visualizations

The notebook automatically generates analysis plots to understand model confidence:

  * **Probability Distributions:** Histograms showing the separation between Real and Fake scores.
  * **ROC Curve:** Visualizing the True Positive vs. False Positive rate.
  * **Precision-Recall Curve:** To maximize F1-score.

## 📝 License

This project is open-source. Please ensure you comply with the license terms of the underlying pre-trained model (Wav2Vec2-XLS-R) and the dataset used.

-----

*Created for the Deep Detect Challenge.*
