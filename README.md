# Automated 38-Class Wafer Map Defect Classification

A deep learning solution for classifying semiconductor wafer defect patterns into 38 distinct classes using convolutional neural networks (CNNs) with Keras/TensorFlow.

## Problem Statement

Semiconductor wafer inspection is critical for yield analysis and quality control, but manual defect triage is slow and subjective. This project automates the classification of wafer surface maps into 38 standardized defect-pattern classes, enabling rapid, reproducible fault diagnosis and root-cause analysis.

**Key Challenges:**
- Small image resolution (52×52 pixels)
- Multi-class classification (38 classes)
- Potential class imbalance
- Need for interpretable predictions (explainability)
- Deployment requirements (ONNX export, low-latency inference)

## Dataset

**Source:** `Wafer_Map_Datasets.npz`

- **Images (X):** Grayscale wafer maps, shape `(N, 52, 52)`
  - Pixel values: 0, 1, 2 (normalized to [0, 1])
  - Represents spatial distribution of defects
  
- **Labels (y_multi):** Multi-hot encoded 8-dimensional vectors, shape `(N, 8)`
  - Converted to 38 unique single-class indices
  - Mapping stored in `pattern_mapping.json`

- **Splits:**
  - Training: 80% (stratified)
  - Validation: 10% (stratified)
  - Test: 10% (stratified)

## Architecture

### CNN Model

```
Input (52, 52, 1)
↓
Conv2D(32) + BatchNorm + MaxPool
↓
Conv2D(64) + BatchNorm + MaxPool
↓
Conv2D(128) + BatchNorm + MaxPool
↓
Flatten
↓
Dense(256) + ReLU + Dropout(0.5)
↓
Dense(38) + Softmax
```

- **Optimizer:** Adam
- **Loss:** Categorical Crossentropy
- **Metrics:** Accuracy, Per-class Precision/Recall/F1, ROC AUC
- **Regularization:** Dropout, BatchNormalization, Early Stopping (patience=6)

## Installation & Requirements

### Prerequisites
- Python 3.8+
- TensorFlow 2.10+
- NumPy, Matplotlib, Seaborn, scikit-learn

### Setup

1. **Clone/download the project:**
   ```bash
   cd "c:\Users\prasi\Desktop\research piggi\Sandisk Wafer"
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify environment:**
   ```bash
   python -c "import tensorflow as tf; print(f'TF version: {tf.__version__}')"
   ```

## Usage

### Running the Full Pipeline

Open and run [cnn38_class_wafer.ipynb](cnn38_class_wafer.ipynb) in Jupyter/VS Code:

```bash
jupyter notebook cnn38_class_wafer.ipynb
```

**Execution flow:**
1. Install optional packages (tf2onnx, seaborn, scikit-learn)
2. Load and preprocess `Wafer_Map_Datasets.npz`
3. Build 8-to-38 class mapping
4. Create train/val/test splits (stratified)
5. Compile and train CNN model
6. Evaluate on test set
7. Generate confusion matrix, per-class metrics, ROC curves
8. Visualize training curves
9. Save best model (`.keras`) and convert to ONNX
10. Generate explainability heatmaps (Grad-CAM, LRP-style)

### Key Cells

| Cell # | Description |
|--------|-------------|
| 0 | Imports & environment check |
| 1 | Load `.npz` dataset |
| 2 | Build 8-dim → 38-class mapping |
| 3 | Count samples per class |
| 4 | Preprocess images, stratified splits |
| 5 | Define CNN architecture |
| 6 | Train with early stopping & checkpointing |
| 7 | Plot training curves |
| 8 | Test set evaluation & inference timing |
| 9 | 38×38 confusion matrix with values |
| 10 | Per-class accuracy bar chart |
| 11 | Per-class precision/recall/F1, micro/macro F1 |
| 12 | ROC AUC per-class curves (sample) |
| 13 | Save Keras model & convert to ONNX |
| 14 | Save class mapping to JSON |
| 15 | Grad-CAM function definition |
| 16 | Grad-CAM visualization on test sample |
| 17 | LRP-style heatmap function |
| 18 | LRP visualization |

### Expected Outputs

After running all cells, you'll find:

```
best_38class_model.keras          # Best checkpoint (lowest val loss)
wafer_38class_model.keras         # Final trained model
wafer_38class_model.onnx          # ONNX format (cross-platform inference)
pattern_mapping.json              # Class index ↔ 8-dim pattern vector mapping
```

**Visualizations** (displayed inline):
- Training & validation accuracy/loss curves
- 38×38 confusion matrix heatmap
- Per-class accuracy bar chart
- ROC curves (sample classes)
- Grad-CAM and LRP explainability overlays

## Evaluation Metrics

### Overall Performance
- **Accuracy:** % of test samples classified correctly
- **Inference Time:** avg time per sample (milliseconds)

### Per-Class Metrics
- **Precision:** true positives / (true positives + false positives)
- **Recall:** true positives / (true positives + false negatives)
- **F1 Score:** harmonic mean of precision and recall
- **ROC AUC:** area under receiver operating characteristic curve (one-vs-rest)

### Aggregated
- **Macro F1:** unweighted average across all classes (treats all equally)
- **Micro F1:** equivalent to overall accuracy for multiclass

### Confusion Matrix
- 38×38 grid showing true vs. predicted class distribution
- Diagonal = correct predictions; off-diagonal = misclassifications

## Explainability

### Grad-CAM (Gradient-weighted Class Activation Mapping)
- Highlights which regions of the wafer map influenced the model's decision
- Useful for validating that the CNN attends to meaningful defect patterns

### LRP-style Heatmap (Gradient × Input)
- Alternative attribution method: element-wise product of gradients and input
- Symmetric treatment of pixels (positive and negative contributions)

## Model Export & Deployment

### Keras Format
```python
model.save("wafer_38class_model.keras")
# Load:
from tensorflow.keras.models import load_model
model = load_model("wafer_38class_model.keras")
```

### ONNX Format
```python
import tf2onnx
spec = (tf.TensorSpec((None, 52, 52, 1), tf.float32, name="input"),)
model_proto, _ = tf2onnx.convert.from_keras(model, input_signature=spec, opset=15)
with open("wafer_38class_model.onnx", "wb") as f:
    f.write(model_proto.SerializeToString())
```

Benefits:
- Cross-platform inference (C++, .NET, Node.js, etc.)
- Hardware acceleration compatibility
- No TensorFlow runtime required

## Class Mapping

The file `pattern_mapping.json` maps class indices to 8-dimensional defect vectors:

```json
{
  "num_classes_detected": 38,
  "pattern_idx_to_vector": {
    "0": [0, 0, 0, 0, 0, 0, 0, 0],
    "1": [0, 0, 0, 0, 0, 0, 0, 1],
    ...
    "37": [1, 1, 1, 1, 1, 1, 1, 1]
  }
}
```

You can manually add human-readable class names (C1–C38 per dataset documentation) for better interpretability.

## Project Structure

```
Sandisk Wafer/
├── cnn38_class_wafer.ipynb              # Main training & evaluation notebook
├── cnn.ipynb                            # (Legacy or complementary notebook)
├── Wafer_Map_Datasets.npz               # Raw dataset
├── requirements.txt                      # Python dependencies
├── README.md                            # This file
└── (Outputs after running notebook)
    ├── best_38class_model.keras
    ├── wafer_38class_model.keras
    ├── wafer_38class_model.onnx
    └── pattern_mapping.json
```

## Dependencies

See `requirements.txt` for full list. Key packages:

- **tensorflow** ≥ 2.10 — Deep learning framework
- **numpy** — Numerical computation
- **scikit-learn** — Metrics, train/test split
- **matplotlib, seaborn** — Visualization
- **tf2onnx** — Model conversion
- **opencv-python (cv2)** — Image processing

## Performance Targets & Success Criteria

- **Macro F1 Score:** ≥ 0.70 (balanced across all 38 classes)
- **Minimum Per-Class Recall:** ≥ 0.50 for mission-critical defect types
- **Inference Latency:** < 100 ms per sample on standard CPU
- **Model Size:** ≤ 5 MB (for on-device deployment)

*Adjust targets based on yield/quality tolerance and business requirements.*

## Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'tensorflow'`
**Solution:**
```bash
pip install tensorflow
```

### Issue: Dataset file not found
**Solution:** Ensure `Wafer_Map_Datasets.npz` is in the same directory as the notebook, or update the path in Cell 1.

### Issue: CUDA/GPU not detected
**Solution:** The notebook runs on CPU by default. For GPU acceleration, install `tensorflow[and-cuda]` and ensure NVIDIA drivers are installed.

### Issue: Memory error during training
**Solution:** Reduce batch size (Cell 6) from 64 to 32 or 16. Increase epochs slightly if needed.

### Issue: Low per-class accuracy on specific classes
**Solution:** Check class balance (Cell 3). Consider:
- Data augmentation for underrepresented classes
- Weighted loss function emphasizing minority classes
- Larger model capacity (more filters/layers)

## References & Citation

- **Dataset:** Wafer Map Datasets (semiconductor defect classification)
  - See `Description.pdf` for official class definitions (C1–C38)
  
- **Methods:**
  - Grad-CAM: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization" (2017)
  - LRP: Bach et al., "Layer-wise Relevance Propagation for Neural Networks" (2015)

- **Frameworks:**
  - TensorFlow/Keras: https://tensorflow.org
  - ONNX: https://onnx.ai

## Future Improvements

1. **Data Augmentation:** rotation, flipping, noise injection for smaller classes
2. **Ensemble Methods:** combine multiple models for robustness
3. **Transfer Learning:** fine-tune pretrained ResNet/EfficientNet backbone
4. **Attention Mechanisms:** add attention layers for better spatial reasoning
5. **Real-time Inference:** deploy ONNX model to production pipelines (edge/cloud)
6. **Class Imbalance Handling:** focal loss, SMOTE oversampling
7. **Hyperparameter Optimization:** systematic grid/Bayesian search

## License & Contact

*Add your license and contact information here.*

---

**Last Updated:** February 2026  
**Author:** Research Team - Semiconductor Defect Classification Project
