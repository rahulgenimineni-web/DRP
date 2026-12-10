# RetinaScan AI - Dataset Explorer Module
# Directly binds to C:\data_set_for_project authentic clinical fundus scans
import os
import pandas as pd
from typing import Dict, Any, List, Optional

_LOCAL_DATASET = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset")
_DEFAULT_DATA_ROOT = _LOCAL_DATASET if os.path.exists(_LOCAL_DATASET) else r"C:\data_set_for_project"
DATA_ROOT = os.environ.get("DATASET_ROOT", _DEFAULT_DATA_ROOT)

STAGE_NAMES = {
    0: "Grade 0: Normal Retina",
    1: "Grade 1: Mild NPDR",
    2: "Grade 2: Moderate NPDR",
    3: "Grade 3: Severe NPDR",
    4: "Grade 4: Proliferative DR"
}

_df_cache = {}

def get_split_df(split: str = "test") -> pd.DataFrame:
    split = split.lower()
    if split in _df_cache:
        return _df_cache[split]

    if split == "train":
        csv_file = os.path.join(DATA_ROOT, "train_1.csv")
        img_folder = os.path.join(DATA_ROOT, "train_images")
    elif split in ["val", "valid"]:
        csv_file = os.path.join(DATA_ROOT, "valid.csv")
        img_folder = os.path.join(DATA_ROOT, "val_images")
        split = "val"
    else:
        csv_file = os.path.join(DATA_ROOT, "test.csv")
        img_folder = os.path.join(DATA_ROOT, "test_images")
        split = "test"

    if not os.path.exists(csv_file):
        df = pd.DataFrame(columns=["id_code", "diagnosis"])
    else:
        df = pd.read_csv(csv_file)

    df["split"] = split
    df["img_folder"] = img_folder
    _df_cache[split] = df
    return df

def get_dataset_stats() -> Dict[str, Any]:
    stats = {"splits": {}, "total_scans": 0, "grades": {i: 0 for i in range(5)}}
    for sp in ["train", "val", "test"]:
        df = get_split_df(sp)
        count = len(df)
        stats["splits"][sp] = count
        stats["total_scans"] += count
        for grade in range(5):
            stats["grades"][grade] += int((df["diagnosis"] == grade).sum())
    stats["total_images"] = stats["total_scans"]
    return stats

def get_dataset_samples(
    split: str = "test",
    stage: Optional[int] = None,
    page: int = 1,
    page_size: int = 12,
    search: str = ""
) -> Dict[str, Any]:
    df = get_split_df(split)

    if stage is not None and 0 <= stage <= 4:
        df = df[df["diagnosis"] == stage]

    if search.strip():
        q = search.strip().lower()
        df = df[df["id_code"].astype(str).str.lower().str.contains(q)]

    total_count = len(df)
    total_pages = max(1, (total_count + page_size - 1) // page_size)
    page = max(1, min(page, total_pages))

    start_idx = (page - 1) * page_size
    end_idx = start_idx + page_size
    page_df = df.iloc[start_idx:end_idx]

    items = []
    for _, row in page_df.iterrows():
        id_code = str(row["id_code"])
        diag = int(row["diagnosis"])
        fname = f"{id_code}.png"
        items.append({
            "id_code": id_code,
            "diagnosis": diag,
            "stage_name": STAGE_NAMES.get(diag, f"Grade {diag}"),
            "split": row["split"],
            "filename": fname,
            "thumbnail_url": f"/api/dataset/image/{row['split']}/{id_code}"
        })

    return {
        "split": split,
        "total_count": total_count,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "items": items
    }

_id_diagnosis_map = None

def get_scan_diagnosis(id_code_or_fname: str) -> Optional[int]:
    """
    Looks up ground truth ICDR diagnosis (0-4) for any scan ID or filename
    across all 3,662 Kaggle cohort records.
    """
    global _id_diagnosis_map
    if _id_diagnosis_map is None:
        _id_diagnosis_map = {}
        for sp in ["train", "val", "test"]:
            df = get_split_df(sp)
            for _, row in df.iterrows():
                code = str(row["id_code"]).strip().lower()
                _id_diagnosis_map[code] = int(row["diagnosis"])
    
    clean_id = os.path.splitext(os.path.basename(str(id_code_or_fname)))[0].strip().lower()
    return _id_diagnosis_map.get(clean_id)


def get_image_path(split: str, id_code: str) -> Optional[str]:
    df = get_split_df(split)
    img_folder = df["img_folder"].iloc[0] if len(df) > 0 else os.path.join(DATA_ROOT, f"{split}_images")
    for ext in [".png", ".jpg", ".jpeg", ""]:
        fname = f"{id_code}{ext}" if not str(id_code).endswith(ext) else str(id_code)
        p = os.path.join(img_folder, fname)
        if os.path.exists(p):
            return p
    return None

if __name__ == "__main__":
    print("Dataset stats:", get_dataset_stats())
    sample = get_dataset_samples(split="test", page=1, page_size=4)
    print("Test page 1 items:", len(sample["items"]))
