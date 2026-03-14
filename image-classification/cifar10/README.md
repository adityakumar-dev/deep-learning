# 🧠 CIFAR-10 CNN Image Classifier

A Convolutional Neural Network trained **from scratch** on the CIFAR-10 dataset using TensorFlow/Keras.  
No pretrained weights, no transfer learning — pure custom architecture.

---

## 🏆 Final Result

| Metric | Value |
|---|---|
| **Test Accuracy** | **91.18%** |
| Test Loss | 0.276 |
| Epochs | 40 |
| Training time/epoch | ~27s |
| GPU | NVIDIA RTX 3050 6GB Laptop |
| TensorFlow version | 2.x |

---

## 📊 Progress Over Time

Each improvement had a clear reason:

| Run | Val Acc | What changed |
|---|---|---|
| Baseline | ~79% | Single conv/block, `Flatten`, `ImageDataGenerator`, 20 epochs, no callbacks |
| Run 2 | 82.3% | Fixed deprecated APIs, modern `tf.data` pipeline, added `EarlyStopping` + `ReduceLROnPlateau` |
| Run 3 | 86.6% | Double conv per block, `GlobalAveragePooling2D` instead of `Flatten` |
| **Run 4** | **91.18%** | Increased to 40 epochs → LR scheduler had room to fire 3 times |

---

## 🗂️ Dataset

**CIFAR-10** — 60,000 colour images (32×32 pixels, RGB) across 10 classes.

| Split | Samples |
|---|---|
| Training | 50,000 |
| Test | 10,000 |

**Classes:**
`airplane` · `automobile` · `bird` · `cat` · `deer` · `dog` · `frog` · `horse` · `ship` · `truck`

---

## 🏗️ Architecture

A **VGG-style CNN** with 4 convolutional blocks + classifier head.

```
Input (32×32×3)
│
├── Block 1: Conv2D(64) × 2 → BN → LeakyReLU → MaxPool → Dropout(0.25)
├── Block 2: Conv2D(128) × 2 → BN → LeakyReLU → MaxPool → Dropout(0.25)
├── Block 3: Conv2D(256) × 2 → BN → LeakyReLU → MaxPool → Dropout(0.30)
├── Block 4: Conv2D(512) × 2 → BN → LeakyReLU → MaxPool → Dropout(0.30)
│
├── GlobalAveragePooling2D
├── Dense(256) → BN → LeakyReLU → Dropout(0.50)
└── Dense(10, softmax)
```

### Design Decisions

| Choice | Why |
|---|---|
| Double Conv per block | More feature extraction before each downsampling step |
| Filters double per block (64→512) | Deeper layers learn more abstract, complex patterns |
| `BatchNormalization` | Stabilises training, allows higher learning rates |
| `LeakyReLU(slope=0.1)` | Avoids "dead neuron" problem of standard ReLU |
| `MaxPooling2D(2×2)` | Halves spatial size, reduces computation, adds position robustness |
| `Dropout` | Randomly drops neurons to prevent overfitting |
| `GlobalAveragePooling2D` | Averages each feature map → far fewer parameters than `Flatten`, better regularisation |
| `softmax` output | Converts scores to probabilities summing to 1.0 |

---

## ⚙️ Preprocessing & Augmentation

### Normalisation
```python
images = images / 255.0  # scale pixel values from [0, 255] → [0.0, 1.0]
```

### Data Pipeline (`tf.data`)
Modern replacement for the deprecated `ImageDataGenerator`.  
Augmentation runs **on the GPU** and `.prefetch()` eliminates idle GPU time.

```python
train_ds = (
    tf.data.Dataset.from_tensor_slices((i_train, c_train))
    .shuffle(10000)
    .batch(32)
    .map(lambda x, y: (augment(x, training=True), y), num_parallel_calls=AUTOTUNE)
    .prefetch(AUTOTUNE)
)
```

### Augmentation Layers

| Layer | Effect |
|---|---|
| `RandomFlip("horizontal")` | Mirror image left ↔ right |
| `RandomRotation(15/360)` | Tilt up to ±15° |
| `RandomTranslation(0.1, 0.1)` | Shift position up to 10% |

> Augmentation is applied **only during training**. Validation data is never augmented.

---

## 🚀 Training

```python
cnn.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",  # use when labels are integers, not one-hot
    metrics=["accuracy"]
)

cnn.fit(train_ds, epochs=40, validation_data=val_ds, callbacks=[...])
```

### Callbacks

| Callback | Config | Purpose |
|---|---|---|
| `EarlyStopping` | `patience=5, restore_best_weights=True` | Stops training if val_accuracy doesn't improve for 5 epochs, rewinds to best |
| `ReduceLROnPlateau` | `factor=0.5, patience=3` | Halves the learning rate after 3 epochs of no improvement |

**Learning rate schedule (Run 4):**
```
Epoch 1–22:   LR = 0.001
Epoch 23+:    LR = 0.0005   (+2% accuracy jump)
Epoch 31+:    LR = 0.00025  (+0.5% accuracy jump)
Epoch 38+:    LR = 0.000125 (+0.5% accuracy jump)
```

---

## 📁 Files

| File | Description |
|---|---|
| `cnn_cifar10_dataset.ipynb` | Main notebook — full pipeline from data loading to inference |
| `cifar10_cnn.keras` | Saved trained model (load with `tf.keras.models.load_model(...)`) |
| `README.md` | This file |

---

## 🔄 Load & Use the Saved Model

```python
import tensorflow as tf
import numpy as np

model = tf.keras.models.load_model("cifar10_cnn.keras")

# Single image inference
image = ...  # shape (32, 32, 3), values in [0.0, 1.0]
probs = model.predict(image[np.newaxis, ...])  # add batch dimension
predicted_class = np.argmax(probs[0])
```

---

## 💡 What to Try Next

- **More augmentation** — `RandomZoom`, `RandomContrast`, `CutMix`, `Mixup`
- **Residual connections** — skip connections like in ResNet to allow much deeper networks
- **Transfer learning** — fine-tune `EfficientNetV2` or `ResNet50` pretrained on ImageNet
- **Cosine LR schedule** — instead of `ReduceLROnPlateau`, use a smooth cosine decay
- **Label smoothing** — softens the target from `1.0` to `0.9`, improves generalisation
