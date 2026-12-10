-- ============================================================================
-- RetinaScan AI: Clinical Diagnostic Suite - Database Schema (SQLite 3)
-- Hybrid CNN-LSTM Attention Network for Automated Diabetic Retinopathy Detection
-- ============================================================================

-- 1. Patients Registry Table
CREATE TABLE IF NOT EXISTS patients (
    patient_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    age INTEGER NOT NULL,
    gender TEXT NOT NULL,
    contact TEXT,
    diabetes_type TEXT DEFAULT 'Type 2 Diabetes',
    duration_years INTEGER DEFAULT 8,
    hba1c REAL DEFAULT 7.5,
    attending_physician TEXT DEFAULT 'Dr. E. Murali, MD',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Fundus Scans and Diagnostic Severity Records
CREATE TABLE IF NOT EXISTS scans (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT NOT NULL,
    eye TEXT NOT NULL,                     -- 'OD (Right Eye)' or 'OS (Left Eye)'
    source TEXT DEFAULT 'upload',          -- 'upload', 'dataset_cohort', 'preset_sample'
    image_name TEXT,
    predicted_stage INTEGER NOT NULL,      -- 0: Normal, 1: Mild, 2: Moderate, 3: Severe, 4: PDR
    stage_name TEXT NOT NULL,
    icdr_code TEXT NOT NULL,               -- 'ICDR Grade 0' to 'ICDR Grade 4'
    confidence REAL NOT NULL,              -- Predicted Softmax Confidence percentage (e.g. 97.5)
    risk_level TEXT NOT NULL,              -- 'Normal', 'Low', 'Moderate', 'High', 'Critical'
    urgency TEXT NOT NULL,                 -- 'Routine', 'Semi-Routine', 'Urgent', 'Emergency'
    action_plan TEXT NOT NULL,             -- Clinical recommendations (Laser, Anti-VEGF, Follow-up)
    clinical_findings_json TEXT,           -- JSON array of anatomical microvascular observations
    probabilities_json TEXT,               -- JSON array of 5-stage class probabilities
    raw_b64 TEXT,                          -- Base64 encoded cropped raw fundus photograph
    clahe_b64 TEXT,                        -- Base64 encoded Green-Channel CLAHE image (540nm)
    gradcam_b64 TEXT,                      -- Base64 encoded Grad-CAM class activation heatmap
    attention_b64 TEXT,                    -- Base64 encoded Bahdanau spatial attention overlay
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id) ON DELETE CASCADE
);

-- 3. Hospital Users and Role-Based Access Control (RBAC)
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    email TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL,                    -- 'doctor', 'technician', 'patient', 'admin'
    full_name TEXT NOT NULL,
    hospital_name TEXT DEFAULT 'Siddharth Institute Medical Center',
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 4. Clinical Verification & Audit Trail (Medical Compliance)
CREATE TABLE IF NOT EXISTS diagnostic_audit_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id INTEGER,
    doctor_id INTEGER,
    ai_predicted_stage INTEGER,
    doctor_confirmed_stage INTEGER,
    clinical_notes TEXT,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (scan_id) REFERENCES scans(id),
    FOREIGN KEY (doctor_id) REFERENCES users(id)
);

-- Indexes for Fast Query Performance
CREATE INDEX IF NOT EXISTS idx_scans_patient ON scans(patient_id);
CREATE INDEX IF NOT EXISTS idx_scans_stage ON scans(predicted_stage);
CREATE INDEX IF NOT EXISTS idx_scans_timestamp ON scans(timestamp);
