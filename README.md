# model-comparison-MLP-CNN-
# Fruits Image Classification using MLP and CNN

A deep learning project that classifies fruit images into 3 categories — **Apple, Cherry, and Tomatoe** — using two models: Multilayer Perceptron (MLP) and Convolutional Neural Network (CNN). Built as part of a Neural Networks and Deep Learning assignment.

---

## Results

| Metric | MLP | CNN |
|---|---|---|
| Test Accuracy | 75.31% | 88.07% |
| Test Loss | 1.1657 | 0.7000 |
| Training Time | 3675.8s | 5761.5s |
| Parameters | 31,384,067 | 4,812,867 |

**CNN outperforms MLP by ~13% accuracy with 6.5x fewer parameters.**

---

## Dataset

- **Name:** Fruits-360 Dataset (3-body-problem subset)
- **Classes:** Apple, Cherry, Tomatoe (with many sub-varieties each)
- **Image Size:** 100 x 100 pixels, RGB
- **Structure:**
```
fruitsDataset/
    Training/
        Apple/
            Apple Red 1/
            Apple Red 2/
            ...
        Cherry/
            Cherry 1/
            Cherry Sour 1/
            ...
        Tomatoe/
            Tomato 1/
            Tomato Cherry Red 1/
            ...
    Test/
        Apple/
        Cherry/
        Tomatoe/
```

**Download the dataset here:**  
🔗 https://drive.google.com/drive/folders/1UXXGk_4_FIv0KJMCZT6vvfBrYXmk5mMR?usp=drive_link

---

## Models

### MLP (Multilayer Perceptron)
- Flattens the 100x100x3 image into 30,000 numbers
- Passes through Dense layers: 1024 → 512 → 256 → output
- Uses BatchNormalization and Dropout to reduce overfitting
- **Limitation:** Loses all spatial information when image is flattened

### CNN (Convolutional Neural Network)
- Uses 3 convolutional blocks with filters: 32 → 64 → 128
- Each block has Conv2D + MaxPooling to detect edges, shapes, textures
- Final Dense layers for classification
- **Advantage:** Preserves spatial structure of the image throughout

---

## What's in the Notebook

- Data loading from nested folder structure using rglob
- TensorFlow tf.data pipeline with augmentation (flip, brightness, contrast)
- MLP and CNN model architecture with summaries
- Training with EarlyStopping and ReduceLROnPlateau callbacks
- Training vs Validation Accuracy curves
- Training vs Validation Loss curves
- Confusion Matrix for both models
- Classification Report (precision, recall, F1-score)
- Side-by-side model comparison table
- Image prediction cell (upload any fruit image)
- Video prediction cell (upload any fruit video)
- Final explanation and conclusion

---

## How to Run

1. Open the notebook in **Google Colab**
2. Upload the dataset to your **Google Drive**
3. Enable **GPU** — Runtime → Change runtime type → T4 GPU
4. Run all cells from top to bottom

> The notebook copies the dataset from Drive to Colab local disk before training. This makes training 10x faster. It takes around 10 minutes once but is worth it.

---

## Tech Stack

- Python 3
- TensorFlow / Keras
- NumPy, Matplotlib, Seaborn
- Scikit-learn
- Google Colab

---

## Conclusion

CNN is the better model for image classification. It learns spatial features like edges, textures, and shapes using convolutional filters — which is exactly what is needed to distinguish between fruits. MLP simply flattens the image and loses all spatial information, which is why it performs significantly worse despite having far more parameters.
