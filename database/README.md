# Database Tier: SQLite Clinical Electronic Health Records & Audit Trail

## Overview
The **Database Tier** manages all persistent data storage for **RetinaScan AI**. Designed around an embedded, ACID-compliant **SQLite 3** relational engine, it securely stores patient profiles, longitudinal fundus scan records, visual explainability artifacts, user authentication credentials, and clinical audit logs for healthcare regulatory compliance.

---

## Directory Structure
```
database/
├── database.py   # Python database access layer (CRUD operations, connection pooling, seed data)
├── retinascan.db # Active SQLite 3 database file (contains EHR records and longitudinal scans)
├── schema.sql    # Complete SQL Data Definition Language (DDL) and indexing schema
└── README.md     # Tier documentation (this file)
```

---

## Relational Schema Architecture (`schema.sql`)

### 1. Patients Registry (`patients`)
Stores core patient demographics, clinical metabolic parameters, and attending physician assignments:
* `patient_id` (TEXT, PK): Unique hospital identification code (e.g. `PAT-1001`).
* `name` (TEXT): Full patient legal name.
* `age` (INTEGER), `gender` (TEXT), `contact` (TEXT).
* `diabetes_type` (TEXT): Type 1 Diabetes, Type 2 Diabetes, or Gestational Diabetes.
* `duration_years` (INTEGER): Years since diabetes diagnosis.
* `hba1c` (REAL): Glycated hemoglobin percentage (indicator of glycemic control).
* `attending_physician` (TEXT): Name of responsible ophthalmologist or endocrinologist.
* `created_at` (TIMESTAMP): Registration timestamp.

### 2. Fundus Scans & Diagnostic Severity Records (`scans`)
Captures each diagnostic event, AI staging outputs, and generated visual explainability maps:
* `id` (INTEGER, PK, AUTOINCREMENT): Scan event identifier.
* `patient_id` (TEXT, FK): Foreign key referencing `patients.patient_id`.
* `eye` (TEXT): `OD (Right Eye)` or `OS (Left Eye)`.
* `source` (TEXT): `upload`, `dataset_cohort`, or `preset_sample`.
* `image_name` (TEXT): File identifier or filename.
* `predicted_stage` (INTEGER): Diagnostic class from 0 (No DR) to 4 (Proliferative DR).
* `stage_name` (TEXT) & `icdr_code` (TEXT): e.g. `Severe Non-Proliferative Retinopathy`, `ICDR Grade 3`.
* `confidence` (REAL): Softmax prediction confidence percentage (e.g. $98.4\%$).
* `risk_level` (TEXT) & `urgency` (TEXT): e.g. `High`, `Urgent (2-4 Weeks)`.
* `action_plan` (TEXT): Clinical protocol recommendations (e.g. PRP, Anti-VEGF, OCT).
* `clinical_findings_json` (TEXT): JSON array of anatomical microvascular lesions detected.
* `probabilities_json` (TEXT): JSON array of 5-stage Softmax probability distribution.
* `raw_b64`, `clahe_b64`, `gradcam_b64`, `attention_b64` (TEXT): Base64-encoded visual imagery for instantaneous rendering without external file dependencies.
* `timestamp` (TIMESTAMP): Time of diagnostic assessment.

### 3. Hospital Users & Role-Based Access Control (`users`)
Supports multi-user hospital deployment with Role-Based Access Control (RBAC):
* Roles: `doctor`, `technician`, `patient`, `admin`.
* Tracks hospital affiliation and cryptographic credentials.

### 4. Clinical Verification & Audit Trail (`diagnostic_audit_logs`)
Maintains an immutable audit trail for medical device regulatory compliance (FDA/CE/HIPAA alignment):
* Logs discrepancies between AI predictions and doctor-confirmed diagnoses.
* Retains clinician feedback and clinical review notes.

---

## High-Performance Indexing
The schema enforces three specialized B-Tree indexes for instantaneous query response during real-time clinical review:
```sql
CREATE INDEX idx_scans_patient ON scans(patient_id);
CREATE INDEX idx_scans_stage ON scans(predicted_stage);
CREATE INDEX idx_scans_timestamp ON scans(timestamp);
```

---

## Python Access Layer (`database.py`)
Provides thread-safe connections with `sqlite3.Row` factory dictionaries and utility routines:
* `get_db()`: Obtains connection to `retinascan.db` using dynamic environment resolution.
* `init_db()`: Bootstraps tables and default cohort patients if database is freshly deployed.
* `get_all_patients()`: Returns patient roster with scan counts and latest diagnosis.
* `get_patient_details(patient_id)`: Fetches demographics and full chronological scan history.
* `save_scan(...)`: Atomically records a diagnostic session into `scans`.
* `get_analytics_summary()`: Aggregates real-time hospital KPIs (total scans, severity distribution, referral rate).
