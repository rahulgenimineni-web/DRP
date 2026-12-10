# RetinaScan AI - SQLite Clinical Database Module
import os
import json
import sqlite3
import time
import hashlib
from typing import List, Dict, Any, Optional

_this_dir = os.path.dirname(os.path.abspath(__file__))
_candidate_paths = [
    os.environ.get("DATABASE_PATH"),
    os.path.join(_this_dir, "retinascan.db"),
    os.path.join(os.path.dirname(_this_dir), "retinascan.db")
]
DB_PATH = next((p for p in _candidate_paths if p and os.path.exists(p)), os.path.join(_this_dir, "retinascan.db"))

SALT = "retinascan_med_salt_2026"

def hash_password(password: str) -> str:
    """Computes SHA-256 hash with cryptographic salt."""
    return hashlib.sha256((password + SALT).encode("utf-8")).hexdigest()

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS patients (
        patient_id TEXT PRIMARY KEY,
        name TEXT,
        age INT,
        gender TEXT,
        contact TEXT,
        diabetes_type TEXT,
        duration_years INT,
        hba1c REAL,
        attending_physician TEXT,
        created_at TEXT
    )
    """)
    c.execute("""
    CREATE TABLE IF NOT EXISTS scans (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        patient_id TEXT,
        eye TEXT,
        source TEXT,
        image_name TEXT,
        predicted_stage INT,
        stage_name TEXT,
        icdr_code TEXT,
        confidence REAL,
        risk_level TEXT,
        urgency TEXT,
        action_plan TEXT,
        clinical_findings_json TEXT,
        probabilities_json TEXT,
        raw_b64 TEXT,
        clahe_b64 TEXT,
        gradcam_b64 TEXT,
        attention_b64 TEXT,
        timestamp TEXT
    )
    """)

    # Users Table for Role-Based Access Control (Admin vs Doctor/Staff)
    c.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        email TEXT,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL,               -- 'admin' or 'doctor' / 'staff'
        full_name TEXT NOT NULL,
        department TEXT DEFAULT 'Ophthalmology',
        status TEXT DEFAULT 'active',     -- 'active' or 'suspended'
        created_by TEXT DEFAULT 'system',
        created_at TEXT
    )
    """)

    # Clinical Audit & Regulatory Compliance Log
    c.execute("""
    CREATE TABLE IF NOT EXISTS diagnostic_audit_logs (
        log_id INTEGER PRIMARY KEY AUTOINCREMENT,
        scan_id INTEGER,
        doctor_username TEXT,
        ai_predicted_stage INTEGER,
        doctor_confirmed_stage INTEGER,
        clinical_notes TEXT,
        timestamp TEXT
    )
    """)

    # Seed Admin User (Requested: ID: rahulgenimineni, Password: rahul2811)
    c.execute("SELECT * FROM users WHERE username = 'rahulgenimineni'")
    if not c.fetchone():
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        admin_hash = hash_password("rahul2811")
        c.execute("""
        INSERT INTO users (username, email, password_hash, role, full_name, department, status, created_by, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            "rahulgenimineni",
            "rahul@retinascan.ai",
            admin_hash,
            "admin",
            "Rahul Genimineni",
            "Executive Hospital Administration / Chief Medical IT",
            "active",
            "system",
            now
        ))

    # Seed Default Clinician Account (Dr. Aris Thorne)
    c.execute("SELECT * FROM users WHERE username = 'dr.thorne'")
    if not c.fetchone():
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        doc_hash = hash_password("Doctor@2026")
        c.execute("""
        INSERT INTO users (username, email, password_hash, role, full_name, department, status, created_by, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            "dr.thorne",
            "thorne@retinascan.ai",
            doc_hash,
            "doctor",
            "Dr. Aris Thorne, MD",
            "Vitreoretinal Surgery & Medical Retina",
            "active",
            "rahulgenimineni",
            now
        ))

    # Seed Patients if empty
    c.execute("SELECT COUNT(*) as count FROM patients")
    if c.fetchone()["count"] == 0:
        pts = [
            ("PAT-2026-9041", "Eleanor Vance", 58, "Female", "+1 (555) 234-8901", "Type 2 Diabetes", 12, 8.4, "Dr. Aris Thorne, MD", "2026-08-10 09:30:00"),
            ("PAT-2026-8812", "Arthur Pendelton", 64, "Male", "+1 (555) 789-1234", "Type 2 Diabetes", 15, 9.1, "Dr. Sarah Lin, MD", "2026-08-15 11:15:00"),
            ("PAT-2026-7734", "Maya Krishnan", 42, "Female", "+1 (555) 345-6789", "Type 1 Diabetes", 20, 7.2, "Dr. Aris Thorne, MD", "2026-08-20 14:00:00"),
            ("PAT-2026-6520", "David O'Connor", 51, "Male", "+1 (555) 901-2345", "Type 2 Diabetes", 6, 6.8, "Dr. Aris Thorne, MD", "2026-09-01 16:45:00")
        ]
        c.executemany("INSERT INTO patients VALUES (?,?,?,?,?,?,?,?,?,?)", pts)
        scans = [
            ("PAT-2026-9041", "OD (Right Eye)", "clinic_baseline", "baseline_od.png", 0, "No Diabetic Retinopathy", "ICDR Grade 0", 98.4, "Normal / Baseline", "Routine (12 Months)", "Annual routine screening. Maintain HbA1c < 7.0%.", json.dumps(["No visible microaneurysms", "Sharp optic disc"]), json.dumps([0.984, 0.008, 0.004, 0.002, 0.002]), "", "", "", "", "2026-01-15 10:20:00"),
            ("PAT-2026-9041", "OD (Right Eye)", "followup_1", "followup_1_od.png", 1, "Mild Non-Proliferative Retinopathy (NPDR)", "ICDR Grade 1", 94.8, "Low / Early Microvascular Changes", "Semi-Routine (6-12 Months)", "Repeat dilated fundus examination in 6-12 months.", json.dumps(["Isolated microaneurysms detected in superior quadrant"]), json.dumps([0.025, 0.948, 0.015, 0.006, 0.006]), "", "", "", "", "2026-09-12 11:30:00"),
            ("PAT-2026-8812", "OS (Left Eye)", "emergency_triage", "severe_npdr_os.png", 3, "Severe Non-Proliferative Retinopathy (NPDR)", "ICDR Grade 3", 96.5, "High / Critical Pre-Proliferative Ischemia", "Urgent (2-4 Weeks)", "Urgent vitreo-retinal specialist consultation within 2 to 4 weeks.", json.dumps(["Severe intraretinal hemorrhages in all 4 quadrants"]), json.dumps([0.005, 0.010, 0.020, 0.965, 0.000]), "", "", "", "", "2026-09-10 14:15:00"),
            ("PAT-2026-7734", "OD (Right Eye)", "emergency", "pdr_od.png", 4, "Proliferative Diabetic Retinopathy (PDR)", "ICDR Grade 4", 97.2, "Critical / Vision-Threatening Emergency", "Emergency (24-48 Hours)", "Immediate emergency vitreoretinal intervention (PRP/Anti-VEGF).", json.dumps(["Neovascularization of the disc (NVD)"]), json.dumps([0.002, 0.005, 0.010, 0.011, 0.972]), "", "", "", "", "2026-09-11 15:45:00")
        ]
        c.executemany("INSERT INTO scans (patient_id, eye, source, image_name, predicted_stage, stage_name, icdr_code, confidence, risk_level, urgency, action_plan, clinical_findings_json, probabilities_json, raw_b64, clahe_b64, gradcam_b64, attention_b64, timestamp) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", scans)
    conn.commit()
    conn.close()

# ============================================================================
# User Authentication & Administrative Access Layer
# ============================================================================

def verify_user(username: str, password: str) -> Optional[Dict[str, Any]]:
    """Verifies username and password against users table."""
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username = ? AND status = 'active'", (username.strip(),))
    row = c.fetchone()
    conn.close()
    if not row:
        return None
    user_dict = dict(row)
    entered_hash = hash_password(password)
    if user_dict["password_hash"] == entered_hash:
        user_dict.pop("password_hash", None)
        return user_dict
    return None

def get_user_by_username(username: str) -> Optional[Dict[str, Any]]:
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT id, username, email, role, full_name, department, status, created_by, created_at FROM users WHERE username = ?", (username,))
    row = c.fetchone()
    conn.close()
    return dict(row) if row else None

def get_all_users() -> List[Dict[str, Any]]:
    """Lists all hospital users (excluding password hashes) for Admin inspection."""
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT id, username, email, role, full_name, department, status, created_by, created_at FROM users ORDER BY created_at DESC")
    users = [dict(r) for r in c.fetchall()]
    conn.close()
    return users

def create_user(username: str, password: str, full_name: str, role: str = "doctor", department: str = "Ophthalmology", email: str = "", created_by: str = "admin") -> Dict[str, Any]:
    """Creates a new Doctor or Administrator user (Admin-only privilege)."""
    conn = get_db()
    c = conn.cursor()
    # Check if username exists
    c.execute("SELECT id FROM users WHERE username = ?", (username.strip(),))
    if c.fetchone():
        conn.close()
        raise ValueError(f"Username '{username}' already exists in the hospital registry.")
    
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    pwd_hash = hash_password(password)
    c.execute("""
    INSERT INTO users (username, email, password_hash, role, full_name, department, status, created_by, created_at)
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (username.strip(), email.strip(), pwd_hash, role.strip(), full_name.strip(), department.strip(), "active", created_by.strip(), now))
    conn.commit()
    conn.close()
    return get_user_by_username(username.strip())

def update_user(original_username: str, new_username: str, full_name: str, role: str = "doctor", department: str = "Ophthalmology", email: str = "", password: Optional[str] = None) -> Dict[str, Any]:
    """Updates an existing user account's credentials, ID, role, and details."""
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT id FROM users WHERE username = ?", (original_username.strip(),))
    row = c.fetchone()
    if not row:
        conn.close()
        raise ValueError(f"User '{original_username}' not found.")
    
    user_id = row["id"]

    # Check if new username is already taken by someone else
    if new_username.strip() != original_username.strip():
        c.execute("SELECT id FROM users WHERE username = ? AND id != ?", (new_username.strip(), user_id))
        if c.fetchone():
            conn.close()
            raise ValueError(f"Username '{new_username}' is already in use by another account.")

    # Protect root admin role
    if original_username.strip() == "rahulgenimineni" and role.strip() != "admin":
        role = "admin"

    # Update fields
    if password and password.strip():
        pwd_hash = hash_password(password.strip())
        c.execute("""
        UPDATE users
        SET username = ?, password_hash = ?, full_name = ?, role = ?, department = ?, email = ?
        WHERE id = ?
        """, (new_username.strip(), pwd_hash, full_name.strip(), role.strip(), department.strip(), email.strip(), user_id))
    else:
        c.execute("""
        UPDATE users
        SET username = ?, full_name = ?, role = ?, department = ?, email = ?
        WHERE id = ?
        """, (new_username.strip(), full_name.strip(), role.strip(), department.strip(), email.strip(), user_id))
    
    conn.commit()
    conn.close()
    return get_user_by_username(new_username.strip())

def delete_user(username: str, requester_role: str = "admin") -> bool:
    """Deletes a user account. Root admin rahulgenimineni cannot be deleted."""
    if requester_role != "admin":
        raise PermissionError("Only an administrator can delete staff accounts.")
    if username.strip() == "rahulgenimineni":
        raise ValueError("Root administrator account 'rahulgenimineni' cannot be deleted.")
    
    conn = get_db()
    c = conn.cursor()
    c.execute("DELETE FROM users WHERE username = ?", (username.strip(),))
    affected = c.rowcount
    conn.commit()
    conn.close()
    return affected > 0

def log_diagnostic_audit(scan_id: int, doctor_username: str, ai_stage: int, doctor_stage: int, notes: str = ""):
    """Records doctor review / stage confirmation into compliance audit logs."""
    conn = get_db()
    c = conn.cursor()
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    c.execute("""
    INSERT INTO diagnostic_audit_logs (scan_id, doctor_username, ai_predicted_stage, doctor_confirmed_stage, clinical_notes, timestamp)
    VALUES (?, ?, ?, ?, ?, ?)
    """, (scan_id, doctor_username, ai_stage, doctor_stage, notes, now))
    conn.commit()
    conn.close()

def get_audit_logs(limit: int = 50) -> List[Dict[str, Any]]:
    """Returns recent clinical audit events."""
    conn = get_db()
    c = conn.cursor()
    c.execute("""
    SELECT a.*, s.patient_id, s.image_name, s.confidence
    FROM diagnostic_audit_logs a
    LEFT JOIN scans s ON a.scan_id = s.id
    ORDER BY a.timestamp DESC
    LIMIT ?
    """, (limit,))
    logs = [dict(r) for r in c.fetchall()]
    conn.close()
    return logs

# ============================================================================
# Patients & Scans Layer
# ============================================================================

def get_all_patients():
    conn = get_db()
    c = conn.cursor()
    c.execute("""
    SELECT p.*, COUNT(s.id) as total_scans, MAX(s.predicted_stage) as highest_stage, MAX(s.timestamp) as last_scan_date
    FROM patients p
    LEFT JOIN scans s ON p.patient_id = s.patient_id
    GROUP BY p.patient_id
    ORDER BY p.created_at DESC
    """)
    rows = [dict(r) for r in c.fetchall()]
    conn.close()
    return rows

def get_patient_by_id(patient_id: str):
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,))
    row = c.fetchone()
    conn.close()
    return dict(row) if row else None

def add_or_update_patient(patient_id: str, name: str, age: int, gender: str, contact: str="", diabetes_type: str="Type 2 Diabetes", duration_years: int=8, hba1c: float=7.5, attending_physician: str="Dr. Aris Thorne, MD"):
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,))
    if c.fetchone():
        c.execute("""
        UPDATE patients
        SET name=?, age=?, gender=?, contact=?, diabetes_type=?, duration_years=?, hba1c=?, attending_physician=?
        WHERE patient_id=?
        """, (name, age, gender, contact, diabetes_type, duration_years, hba1c, attending_physician, patient_id))
    else:
        now = time.strftime("%Y-%m-%d %H:%M:%S")
        c.execute("INSERT INTO patients VALUES (?,?,?,?,?,?,?,?,?,?)", (patient_id, name, age, gender, contact, diabetes_type, duration_years, hba1c, attending_physician, now))
    conn.commit()
    conn.close()
    return get_patient_by_id(patient_id)

def delete_patient(patient_id: str):
    conn = get_db()
    c = conn.cursor()
    c.execute("DELETE FROM scans WHERE patient_id = ?", (patient_id,))
    c.execute("DELETE FROM patients WHERE patient_id = ?", (patient_id,))
    conn.commit()
    conn.close()
    return True

def save_scan_record(patient_id: str, eye: str, predicted_stage: int, stage_name: str, icdr_code: str, confidence: float, risk_level: str, urgency: str, action_plan: str, clinical_findings: list, probabilities: list, raw_b64: str="", clahe_b64: str="", gradcam_b64: str="", attention_b64: str="", source: str="upload", image_name: str="fundus.png"):
    conn = get_db()
    c = conn.cursor()
    now = time.strftime("%Y-%m-%d %H:%M:%S")
    c.execute("SELECT * FROM patients WHERE patient_id = ?", (patient_id,))
    if not c.fetchone():
        c.execute("INSERT INTO patients VALUES (?,?,?,?,?,?,?,?,?,?)", (patient_id, "Anonymous Patient", 50, "Unknown", "", "Type 2 Diabetes", 8, 7.5, "Dr. Aris Thorne, MD", now))
    c.execute("""
    INSERT INTO scans (patient_id, eye, source, image_name, predicted_stage, stage_name, icdr_code, confidence, risk_level, urgency, action_plan, clinical_findings_json, probabilities_json, raw_b64, clahe_b64, gradcam_b64, attention_b64, timestamp)
    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (patient_id, eye, source, image_name, predicted_stage, stage_name, icdr_code, confidence, risk_level, urgency, action_plan, json.dumps(clinical_findings), json.dumps(probabilities), raw_b64, clahe_b64, gradcam_b64, attention_b64, now))
    sid = c.lastrowid
    conn.commit()
    conn.close()
    return sid

def get_patient_scans(patient_id: str):
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT * FROM scans WHERE patient_id = ? ORDER BY timestamp DESC", (patient_id,))
    rows = []
    for r in c.fetchall():
        d = dict(r)
        d["clinical_findings"] = json.loads(d.get("clinical_findings_json") or "[]")
        d["probabilities"] = json.loads(d.get("probabilities_json") or "[]")
        rows.append(d)
    conn.close()
    return rows

def get_all_scans(limit: int=50):
    conn = get_db()
    c = conn.cursor()
    c.execute("""
    SELECT s.*, p.name as patient_name, p.age as patient_age, p.gender as patient_gender
    FROM scans s
    JOIN patients p ON s.patient_id = p.patient_id
    ORDER BY s.timestamp DESC
    LIMIT ?
    """, (limit,))
    rows = []
    for r in c.fetchall():
        d = dict(r)
        d["clinical_findings"] = json.loads(d.get("clinical_findings_json") or "[]")
        d["probabilities"] = json.loads(d.get("probabilities_json") or "[]")
        rows.append(d)
    conn.close()
    return rows

def get_analytics_summary():
    conn = get_db()
    c = conn.cursor()
    c.execute("SELECT COUNT(*) as total_patients FROM patients")
    tp = c.fetchone()["total_patients"]
    c.execute("SELECT COUNT(*) as total_scans FROM scans")
    ts = c.fetchone()["total_scans"]
    c.execute("SELECT predicted_stage, COUNT(*) as count FROM scans GROUP BY predicted_stage ORDER BY predicted_stage ASC")
    sc = {i: 0 for i in range(5)}
    for r in c.fetchall():
        sc[r["predicted_stage"]] = r["count"]
    c.execute("SELECT COUNT(*) as referable FROM scans WHERE predicted_stage >= 2")
    ref = c.fetchone()["referable"]
    c.execute("SELECT AVG(confidence) as avg_conf FROM scans")
    avg_c = c.fetchone()["avg_conf"] or 96.5
    conn.close()
    return {
        "total_patients": tp,
        "total_scans": ts,
        "stage_distribution": sc,
        "referable_count": ref,
        "referable_rate": round((ref/ts*100) if ts > 0 else 0, 1),
        "avg_confidence": round(float(avg_c), 1)
    }

if __name__ == "__main__":
    init_db()
    print("Database initialized successfully with Users & Audit support!")
