---
title: RetinaScan AI
emoji: 👁️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
---

# RetinaScan Pro: Autonomous Diabetic Retinopathy Diagnostic System
### Hybrid Deep Learning Architecture for 5-Stage ICDR Severity Grading & Clinical EHR Management

---

## 🏛️ Project Architecture Overview

RetinaScan Pro is engineered using a clean, production-grade **3-Tier Software Architecture**:

```
final year project / diabetic_retinopathy
│
├── 🖥️ frontend/                   --> Presentation Layer (Client UI)
│   ├── static/                    --> CSS stylesheets, client JavaScript, images, sound effects, fonts
│   │   ├── css/                   --> Modern dark-mode glassmorphic styling, animations, responsive grid
│   │   ├── js/                    --> Dashboard logic, image upload, live inference charts, audio alerts
│   │   └── sample_images/         --> Pre-loaded fundus scans for Grades 0–4 instant evaluation
│   ├── templates/                 --> Server-rendered Jinja2 HTML templates
│   │   └── index.html             --> Clinical diagnostic workbench, EHR registry & audit console
│   └── README.md                  --> Frontend technical documentation
│
├── ⚙️ backend/                    --> Business Logic & Machine Learning Inference Layer
│   ├── app.py                     --> FastAPI microservice, REST API endpoints, security, Grad-CAM routes
│   ├── sri_agent.py               --> AI Clinical Vision Specialist agent & interactive clinical reasoning
│   ├── models/                    --> Deep Neural Network Definitions
│   │   └── retina_model.py        --> Hybrid EfficientNet-B0 + Bidirectional LSTM + Additive Attention
│   ├── pipeline/                  --> Medical Computer Vision Processing Pipeline
│   │   ├── dataset.py             --> Circular fundus masking, 540nm Green CLAHE, tensor normalization
│   │   └── explainability.py      --> LayerCAM / Grad-CAM visual heatmaps, Bahdanau attention map overlays
│   ├── weights/                   --> PyTorch pre-trained weights (`best_model.pth` & ablation checkpoints)
│   └── README.md                  --> Backend endpoints & pipeline documentation
│
├── 🗄️ database/                   --> Data Persistence Layer
│   ├── retinascan.db              --> Active SQLite Clinical Database (EHR, Patient Registry, Diagnostic History)
│   ├── schema.sql                 --> Relational DB table definitions & schema
│   ├── database.py                --> SQLite connection manager, thread-safe session handler & CRUD APIs
│   └── README.md                  --> Database schema documentation & table relationships
│
├── 📄 research_paper/ (or docs/)  --> Academic & Research Publication Deliverables
│   ├── Diabetic_Retinopathy_IEEE_Research_Paper.docx --> IEEE Double-Column Camera-Ready Manuscript (.docx)
│   ├── Diabetic_Retinopathy_IEEE_Research_Paper.pdf  --> Compiled IEEE Research Paper (.pdf)
│   ├── IEEE_Diabetic_Retinopathy_Research_Paper.tex  --> Complete LaTeX source code
│   ├── Diabetic_Retinopathy_Complete_Project_and_Viva_Guide.pdf --> Project Viva & Defense Q&A Guide
│   ├── ijo-19-04-637.pdf          --> Indian Journal of Ophthalmology baseline benchmark paper
│   └── figures/                   --> High-Resolution 600 DPI Scientific Figures:
│       ├── Figure_1_Normal_vs_Diabetic_Retinopathy.png
│       ├── Figure_1_Normal_vs_Diabetic_Retinopathy_Dark.png
│       ├── Figure_2_ICDR_5Stage_Severity_Grading.png
│       ├── Figure_2_ICDR_5Stage_Severity_Grading_Dark.png
│       ├── Figure_Master_DR_Scientific_Overview.png
│       └── Figure_Master_DR_Scientific_Overview_Dark.png
│
├── 🧪 scripts/                    --> Utilities, Benchmarks & Standalone Tools
│   ├── training/                  --> Model training pipeline (`train.py`, `loss.py`)
│   ├── evaluation/                --> Performance validation, confusion matrix & ROC generator (`evaluate.py`)
│   ├── dataset_explorer.py        --> Interactive fundus dataset inspection tool
│   ├── generate_clean_scientific_figures.py --> Automated generator for publication figures
│   └── test_all_features.py       --> End-to-end integration test suite
│
├── 🚀 run_server.py               --> 1-Click System Launcher (Starts full stack on http://localhost:8000)
├── 📦 requirements.txt            --> Python package dependencies
└── 🐳 Dockerfile / docker-compose --> Optional containerized deployment configs
```

---

## 🚀 Quickstart Guide

### 1. Requirements & Prerequisites
Ensure Python 3.10+ is installed on your system.

Install all required dependencies:
```bash
pip install -r requirements.txt
```

### 2. Launch the System
Run the primary server script from the project root:
```bash
python run_server.py
```
Or alternatively:
```bash
python run.py
```

Open your web browser and navigate to:
👉 **`http://localhost:8000`** (or `http://127.0.0.1:8000`)

---

## 🔐 Default Clinical Credentials

| Role | Username | Password | Access Privileges |
| :--- | :--- | :--- | :--- |
| **System Superuser / Admin** | `rahulgenimineni` | `rahul2811` | Full administrative control, user management, audit logs, model switching |
| **Consultant Ophthalmologist** | `dr.thorne` | `Doctor@2026` | Clinical diagnostics, patient EHR intake, longitudinal scan comparison |

---

## 🧠 Medical AI Inference Pipeline

1. **Circular Masking**: Isolates the retinal disc and removes extraneous black borders/camera apertures.
2. **540nm Green CLAHE**: Enhances contrast on the green channel where hemoglobin absorption is optimal for detecting microaneurysms and hemorrhages.
3. **Hybrid Neural Network**:
   - **Feature Extractor**: Pretrained EfficientNet-B0 backbone.
   - **Sequence Processor**: Bidirectional LSTM modeling spatial relationships across retinal patches.
   - **Attention Mechanism**: Bahdanau Additive Attention pinpointing pathological lesion clusters.
4. **Grad-CAM Explainability**: Visual heatmap overlay highlighting regions driving the clinical classification.
5. **EHR Archival**: Instant diagnostic record persistence into the SQLite database with longitudinal progression tracking.
