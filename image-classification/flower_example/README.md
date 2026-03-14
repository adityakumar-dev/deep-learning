# 🌸 Flower Image Classification: From Scratch to Advanced Fine-Tuning

This repository folder serves as a comprehensive educational guide and implementation for building image classification models using TensorFlow and Keras. 

It maps the journey from creating a basic custom Convolutional Neural Network (CNN) to applying advanced Transfer Learning and 1-Step Fine-Tuning strategies using state-of-the-art architectures like **MobileNetV2** and **DenseNet121**.

## 📁 Repository Structure & Progression

This project is divided into four Jupyter Notebooks, designed to be followed sequentially to understand the impact of architectural choices and transfer learning.

### 1. `cnn_flower_image_classification.ipynb`
* **Concept:** Building a Custom CNN from scratch.
* **Details:** This notebook establishes the baseline. It introduces the dataset setup, `tf.data` pipelines (with caching and prefetching), and builds a standard convolutional network.
* **Outcome:** Achieves a baseline accuracy of around **~76.70%**, demonstrating the limitations of training from scratch on small datasets.

### 2. `MobileNetV2_flower_image_classification_vnet.ipynb`
* **Concept:** Transfer Learning (Feature Extraction).
* **Details:** Replaces the custom CNN with a pre-trained **MobileNetV2** backbone. The base weights (pre-trained on ImageNet) are completely frozen, and only a new classification head (Dense layers) is trained.
* **Outcome:** Massive leap in performance to **~89.10%**, proving the power of reused feature mappings.

### 3. `MobileNetV2_flower_image_classification_vnet_fine_tune.ipynb`
* **Concept:** 1-Step Direct Fine-Tuning & Learning Rate Hypotheses.
* **Details:** Unfreezes the top 40 layers of the MobileNetV2 base alongside an untrained, random classification head. To avoid the **"Random Head Trap"** (where large initial gradients from the random head destroy the pre-trained weights), a strictly controlled, very low learning rate (`1e-5`) is used.
* **Outcome:** Successfully stabilizes training and boosts accuracy to **~89.65%**, proving that 1-step fine-tuning works safely with proper learning rate constraints.

### 4. `DensNet121_flower_image_classification_vnet.ipynb`
* **Concept:** Advanced Architectures & Maximizing Performance.
* **Details:** Applies the exact same 1-step fine-tuning approach (with the `1e-5` LR buffer) to the **DenseNet121** architecture. DenseNet's feed-forward connections between all layers drastically improve feature propagation.
* **Outcome:** Achieves state-of-the-art performance for this dataset at **~92.51%** accuracy.

---

## 🧠 Key Concepts Taught in These Notebooks

If you are using this to teach or review later, pay attention to these core ML engineering practices implemented across the notebooks:

1. **Modern Data Pipelines (`tf.data`):**
   * Utilizing `.map(AUTOTUNE)`, `.cache()`, and `.prefetch(AUTOTUNE)` to prevent I/O bottlenecks during GPU training.
2. **Data Augmentation:**
   * Implementing `keras.Sequential` layers for random flipping, rotation, zooming, and translation to prevent overfitting on small datasets.
3. **The "Random Head Bias" in Fine-Tuning:**
   * Understanding why we normally train the head first *before* unfreezing the base, and how we successfully bypassed this using a heavily constrained Learning Rate (`Adam(1e-5)`).
4. **Callbacks:**
   * `EarlyStopping`: Halting training when `val_accuracy` stops improving and restoring the best weights.
   * `ReduceLROnPlateau`: Dynamically decaying the learning rate by a factor of 0.5 to squeeze out final local minima optimizations.
5. **Edge Deployment (TFLite):**
   * Converting the final, heavy Keras models into lightweight `.tflite` formats ready for mobile or edge-device deployment.

---

## 🚀 Getting Started

**Prerequisites:** Ensure you have your virtual environment activated with TensorFlow and GPU support configured (if available).

```bash
# Example activation (adjust path as needed)
source .venv/bin/activate
```

Open the notebooks sequentially and walk through the cells. Ensure the local dataset path is correctly pointed to your downloaded images folder.

## 📝 Notes for Future Teaching
* **Why did DenseNet beat MobileNet?** Explain to students that MobileNet is optimized for lightweight speed (using depthwise separable convolutions), whereas DenseNet optimizes for feature reusability and gradient flow by connecting every layer to its subsequent layers.
* **Show the Losses:** Point out the difference in the initial loss spikes between the standard Custom CNN and the low learning rate Fine-tuning approaches.