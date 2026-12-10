# Backend Tier: FastAPI Microservice & AI Inference Engine

## Overview
The **Backend Tier** houses the core computational engine of **RetinaScan AI**. It is built with **FastAPI** (Python 3.11) and **PyTorch**, combining high-throughput asynchronous API handling with state-of-the-art computer vision and deep learning inference.

---

## Directory Structure
```
backend/
├── app.py              # Main FastAPI application controller & REST endpoints
├── models/
│   ├── __init__.py
│   └── retina_model.py # HybridRetinaNet PyTorch neural network definition
├── pipeline/
│   ├── __init__.py
│   ├── dataset.py      # Circular crop, green CLAHE preprocessing, dataset loaders
│   └── explainability.py # Grad-CAM & Bahdanau Spatial Attention generator
└── README.md           # Tier documentation (this file)
```

---

## Architecture & Neural Network Details

### 1. Hybrid CNN-BiLSTM-Attention Network (`models/retina_model.py`)
The model addresses the spatial blindness of standard CNNs by combining:
1. **CNN Feature Extractor (EfficientNet-B0):** Extracts rich microvascular representations while preserving a $7 \times 7$ feature grid ($1,280$ channels per spatial token).
2. **2D Positional Embeddings:** Adds learnable positional encodings to the 49 spatial tokens to retain retinal quadrant orientation (Superotemporal, Superonasal, Inferotemporal, Inferonasal, and Macula).
3. **Bidirectional LSTM:** Models sequential quadrant sweeping dynamics across the retinal landscape (hidden dimension = $256$).
4. **Additive Bahdanau Self-Attention:** Computes dynamic importance weights $\alpha_t$ across the 49 spatial regions, yielding a focused context vector:
   $$e_t = \mathbf{v}^\top \tanh(\mathbf{W} \mathbf{h}_t + \mathbf{b})$$
   $$\alpha_t = \frac{\exp(e_t)}{\sum_{k=1}^{49} \exp(e_k)}, \quad \mathbf{c} = \sum_{t=1}^{49} \alpha_t \mathbf{h}_t$$
5. **Linear Classification Head:** Outputs Softmax logits across all 5 ICDR severity stages.

### 2. Clinical Image Preprocessing Pipeline (`pipeline/dataset.py`)
* **Circular Field-of-View Auto-Cropping:** Detects the retinal boundary using thresholding and contour analysis, stripping uninformative dark borders.
* **Green Channel CLAHE (540nm):** Isolates the green channel (where hemoglobin absorbs light maximally) and applies Contrast Limited Adaptive Histogram Equalization with clip limit 2.0 and grid size $8 \times 8$ to dramatically amplify microaneurysms and intraretinal microvascular abnormalities.
* **Normalization:** Scales pixel intensities using ImageNet distribution parameters ($\mu = [0.485, 0.456, 0.406], \sigma = [0.229, 0.224, 0.225]$).

### 3. Dual-Layer Explainability Suite (`pipeline/explainability.py`)
* **Grad-CAM (Gradient-weighted Class Activation Mapping):** Computes gradients of the target class score with respect to the final convolutional feature maps to produce high-resolution pathological heatmaps.
* **Spatial Attention Maps:** Visualizes the learned Bahdanau attention distribution $\alpha$, showing ophthalmologists exactly which retinal quadrants influenced the diagnostic decision.

---

## REST API Endpoints (`app.py`)

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the single-page application dashboard |
| `GET` | `/health` | System health check, PyTorch version, active hardware device (CUDA/CPU) |
| `GET` | `/samples` | Manifest of the 5 pre-loaded clinical reference fundus scans |
| `POST` | `/predict` | Executes circular crop, Green CLAHE, inference, Grad-CAM, and persists scan to EHR |
| `GET` | `/api/dataset/stats` | Summary statistics of the authentic Kaggle dataset partitions |
| `GET` | `/api/dataset/browse` | Paginated cohort explorer for dataset browsing |
| `GET` | `/api/dataset/image/{split}/{id_code}` | High-speed binary streaming of authentic dataset fundus images |
| `GET` | `/api/patients` | Retrieves all registered hospital patients from the database |
| `GET` | `/api/patients/{patient_id}` | Detailed patient record with complete longitudinal scan history |
| `GET` | `/api/analytics` | High-level clinical KPIs (referrals, normal vs abnormal breakdown) |
| `GET` | `/api/benchmark` | Comparative evaluation metrics against baseline literature |
| `POST` | `/chat` | Conversational clinical advisory with Agent Sri |

---

## How to Run Directly
From the project root:
```bash
python -m uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```
Or simply use the unified launcher:
```bash
python run.py
```
