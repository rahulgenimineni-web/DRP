# Frontend Tier: Clinical Diagnostic Dashboard & UI Assets

## Overview
The **Frontend Tier** provides the complete web-based user interface for the **RetinaScan AI** clinical decision-support system. It presents an intuitive, responsive interface for ophthalmologists, clinicians, and medical staff to upload fundus photographs, view automated multi-class diabetic retinopathy staging, inspect visual explainability maps, interact with the AI assistant (**Agent Sri**), and manage longitudinal patient records.

---

## Directory Structure
```
frontend/
├── templates/
│   └── index.html               # Main Single-Page Application (SPA) diagnostic dashboard
├── static/
│   ├── img/
│   │   └── agent_sri_avatar.png # 3D Medical Specialist robot avatar
│   ├── sample_images/           # Pre-validated clinical fundus samples for all 5 stages
│   │   ├── sample_grade_0.png   # Grade 0: Normal / Healthy Retina
│   │   ├── sample_grade_1.png   # Grade 1: Mild NPDR (Isolated Microaneurysms)
│   │   ├── sample_grade_2.png   # Grade 2: Moderate NPDR (Hemorrhages, Hard Exudates)
│   │   ├── sample_grade_3.png   # Grade 3: Severe NPDR (4-2-1 Rule Fulfilled)
│   │   └── sample_grade_4.png   # Grade 4: Proliferative DR (Neovascularization / Vitreous Hemorrhage)
│   └── Diabetic_Retinopathy_Complete_Project_and_Viva_Guide.pdf
└── README.md                    # Tier documentation (this file)
```

---

## Key Components

### 1. Single-Page Application (`templates/index.html`)
The frontend is built with modern HTML5, CSS3, and JavaScript, leveraging Tailwind CSS for a clean, clinical aesthetic. It includes 4 primary views:
* **Diagnostic Console (`view-diagnostics`):**
  * Patient demographic input (ID, Name, Age, Gender, Laterality OD/OS).
  * Multiple image input modalities: Drag-and-drop file upload, webcam fundus capture, authentic Kaggle cohort browser selector, or 1-click preset clinical samples (Grades 0 to 4).
  * 4-Panel Synchronized Diagnostic Viewer:
    1. Cropped & Normalized Raw Fundus Image.
    2. Green-Channel CLAHE (540nm contrast enhancement highlighting microaneurysms).
    3. Grad-CAM Class Activation Heatmap (visualizing critical pathological regions).
    4. Bahdanau Spatial Attention Overlay (highlighting the top-activated retinal quadrants).
  * Staging & Severity Card: ICDR Grade, Stage Name, Softmax Confidence, Urgency, and Tailored Treatment Protocol (e.g. PRP / Anti-VEGF / Routine 12-month screening).
  * Softmax Class Probability Distribution bar chart across all 5 ICDR grades.

* **Authentic Dataset Cohort Explorer (`view-dataset`):**
  * Live pagination and thumbnail browsing of the 3,662 Kaggle fundus dataset images across Train (2,930), Validation (366), and Test (366) partitions.
  * Direct "Analyze This Scan" button to load any authentic image directly into the diagnostic pipeline.

* **Electronic Health Records & Longitudinal Tracker (`view-patients`):**
  * Searchable list of registered hospital patients.
  * Patient profile modal displaying clinical parameters (HbA1c, diabetes duration, attending physician).
  * Chronological longitudinal scan timeline showing grade progression over time.

* **Hospital Analytics & Performance Dashboard (`view-analytics`):**
  * Real-time metrics: Total scans performed, normal vs. abnormal ratio, urgent referral counts.
  * Benchmark comparison matrix contrasting the proposed Hybrid CNN-BiLSTM-Attention network against the baseline paper (*Murali et al., 2026*).

### 2. Conversational Clinical Assistant ("Agent Sri")
* Integrated conversational sidebar powered by the backend knowledge base.
* Clinicians can ask questions such as:
  * *"Explain the significance of the 4-2-1 rule for this patient."*
  * *"Why is the model indicating urgent vitreo-retinal referral?"*
  * *"What are the clinical implications of hard exudates near the fovea?"*

---

## Separation of Concerns
* **No Direct Database Access:** The frontend interacts with data exclusively via RESTful JSON APIs exposed by the backend tier.
* **Stateless Client:** All state is handled in-browser or persisted via backend API calls to ensure zero coupling with server storage mechanics.
