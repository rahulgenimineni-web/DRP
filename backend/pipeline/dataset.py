"""
Diabetic Retinopathy Dataset & Offline Preprocessing Pipeline
Paper Baseline: ijo-19-04-637

Features:
1. Automated circular mask cropping to eliminate non-informative black margins.
2. Green-Channel CLAHE (Contrast Limited Adaptive Histogram Equalization) to isolate microvascular lesions.
3. Albumentations augmentation pipeline (Flips, ShiftScaleRotate, ColorJitter).
4. Offline batch processor for pre-rendered 224x224 caching.
5. Standard PyTorch RetinaDataset and DataLoader factories.
"""

import os
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import albumentations as A
from albumentations.pytorch import ToTensorV2


def crop_fundus_circle(img: np.ndarray, tolerance: int = 15) -> np.ndarray:
    """
    Locates the circular retinal boundary and crops away redundant black borders.
    Maintains 1:1 aspect ratio centered on the optical axis.
    """
    if img is None or img.size == 0:
        return img

    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img.copy()

    # Threshold out background black border
    mask = gray > tolerance

    if np.any(mask):
        row_indices, col_indices = np.where(mask)
        ymin, ymax = int(row_indices.min()), int(row_indices.max())
        xmin, xmax = int(col_indices.min()), int(col_indices.max())

        h = ymax - ymin
        w = xmax - xmin
        diff = abs(h - w)

        # Enforce square aspect ratio around the fundus center
        if h > w:
            xmin = max(0, xmin - diff // 2)
            xmax = min(img.shape[1], xmax + diff // 2)
        elif w > h:
            ymin = max(0, ymin - diff // 2)
            ymax = min(img.shape[0], ymax + diff // 2)

        cropped = img[ymin:ymax, xmin:xmax]
        if cropped.size > 0:
            return cropped

    return img


def apply_green_channel_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_grid_size=(8, 8)) -> np.ndarray:
    """
    Applies CLAHE specifically to the green channel.
    In ophthalmic fundus imaging, the green channel (540-570nm) exhibits maximum optical
    contrast for hemoglobin absorption, making microaneurysms, hemorrhages, and exudates
    sharply distinguishable.
    """
    if img is None or img.size == 0:
        return img

    # Ensure 3-channel RGB
    if len(img.shape) == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    r, g, b = cv2.split(img)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    g_enhanced = clahe.apply(g)
    
    # Recombine channels
    enhanced_rgb = cv2.merge((r, g_enhanced, b))
    return enhanced_rgb

def apply_ben_graham_normalization(img: np.ndarray, sigma: int = 30) -> np.ndarray:
    """
    Ben Graham's local average subtraction normalization for fundus photography.
    Formula: I_norm = 4 * I - 4 * GaussianBlur(I, sigma=30) + 128
    Eliminates illumination gradients and camera sensor color casts.
    """
    if img is None or img.size == 0:
        return img
    blur = cv2.GaussianBlur(img, (0, 0), sigmaX=sigma, sigmaY=sigma)
    normalized = cv2.addWeighted(img, 4.0, blur, -4.0, 128)
    return np.clip(normalized, 0, 255).astype(np.uint8)


def preprocess_fundus_image(
    image_input,
    target_size=(224, 224),
    apply_crop: bool = True,
    apply_clahe: bool = True,
    clip_limit: float = 2.0
) -> np.ndarray:
    """
    Unified clinical preprocessing pipeline:
    1. Read input (str path, PIL Image, or ndarray).
    2. Circular mask border crop.
    3. Bilinear / Area resize to target_size (default 224x224).
    4. Green-channel CLAHE enhancement.
    Returns RGB uint8 array [H, W, 3].
    """
    if isinstance(image_input, str):
        if not os.path.exists(image_input):
            raise FileNotFoundError(f"Image not found at {image_input}")
        img = cv2.imread(image_input)
        if img is None:
            raise ValueError(f"Unable to read image at {image_input}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif isinstance(image_input, Image.Image):
        img = np.array(image_input.convert("RGB"))
    elif isinstance(image_input, np.ndarray):
        img = image_input.copy()
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    if apply_crop:
        img = crop_fundus_circle(img)

    if img.shape[0] != target_size[1] or img.shape[1] != target_size[0]:
        img = cv2.resize(img, target_size, interpolation=cv2.INTER_AREA)

    if apply_clahe:
        img = apply_green_channel_clahe(img, clip_limit=clip_limit)

    return img


def get_transforms(is_train: bool = True):
    """
    Albumentations augmentations:
    Flips, ShiftScaleRotate, ColorJitter, and ImageNet Normalization.
    """
    if is_train:
        return A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=30, p=0.5, border_mode=cv2.BORDER_CONSTANT),
            A.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.03, p=0.4),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
    else:
        return A.Compose([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])


class RetinaDataset(Dataset):
    """
    PyTorch Dataset for Diabetic Retinopathy Grading.
    Supports reading from raw images (with on-the-fly preprocessing)
    or preprocessed cached directory for maximum training throughput.
    """
    def __init__(
        self,
        csv_file: str,
        image_dir: str,
        preprocessed_dir: str = None,
        transform=None,
        target_size=(224, 224),
        filter_to_preprocessed: bool = False,
        max_samples: int = None
    ):
        self.df = pd.read_csv(csv_file)
        self.image_dir = image_dir
        self.preprocessed_dir = preprocessed_dir
        self.transform = transform
        self.target_size = target_size

        # Find columns
        self.id_col = "id_code" if "id_code" in self.df.columns else self.df.columns[0]
        self.label_col = "diagnosis" if "diagnosis" in self.df.columns else (self.df.columns[1] if len(self.df.columns) > 1 else None)

        # Filter to preprocessed if requested
        if filter_to_preprocessed and self.preprocessed_dir and os.path.exists(self.preprocessed_dir):
            avail = set(os.listdir(self.preprocessed_dir))
            self.df = self.df[self.df[self.id_col].apply(lambda x: f"{x}.png" in avail or f"{x}" in avail)].reset_index(drop=True)

        if max_samples is not None and len(self.df) > max_samples:
            self.df = self.df.iloc[:max_samples].reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        image_id = str(row[self.id_col])
        filename = f"{image_id}.png" if not image_id.endswith(".png") else image_id

        # 1. Try reading from preprocessed cache
        img = None
        if self.preprocessed_dir and os.path.exists(self.preprocessed_dir):
            pre_path = os.path.join(self.preprocessed_dir, filename)
            if os.path.exists(pre_path):
                img = cv2.imread(pre_path)
                if img is not None:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # 2. Fallback to raw image with online preprocessing
        if img is None:
            candidate_dirs = []
            if isinstance(self.image_dir, (list, tuple)):
                candidate_dirs.extend(self.image_dir)
            elif self.image_dir:
                candidate_dirs.append(self.image_dir)
                candidate_dirs.append(os.path.join(self.image_dir, "train_images"))
                candidate_dirs.append(os.path.join(self.image_dir, "val_images"))
                candidate_dirs.append(os.path.join(self.image_dir, "test_images"))

            # Default global data set locations if not found
            candidate_dirs.extend([
                r"C:\data_set_for_project\train_images",
                r"C:\data_set_for_project\val_images",
                r"C:\data_set_for_project\test_images"
            ])

            raw_path = None
            for c_dir in candidate_dirs:
                if not os.path.exists(c_dir):
                    continue
                for ext in ["", ".png", ".jpg", ".jpeg"]:
                    test_f = os.path.join(c_dir, f"{image_id}{ext}" if not image_id.endswith(ext) else image_id)
                    if os.path.exists(test_f):
                        raw_path = test_f
                        break
                if raw_path is not None:
                    break

            if raw_path is None:
                raise FileNotFoundError(f"Image {filename} not found in candidate paths: {candidate_dirs[:3]}")

            img = preprocess_fundus_image(raw_path, target_size=self.target_size)

        # 3. Apply augmentations & normalization
        if self.transform:
            augmented = self.transform(image=img)
            tensor_img = augmented["image"]
        else:
            # Fallback simple tensor conversion
            tensor_img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1) / 255.0

        label = int(row[self.label_col]) if self.label_col else -1
        return tensor_img, torch.tensor(label, dtype=torch.long)


def offline_batch_preprocess(
    csv_path: str,
    raw_images_dir: str,
    output_dir: str,
    target_size=(224, 224),
    max_images: int = None
):
    """
    Offline preprocessor: Crops circular boundary, applies green-channel CLAHE,
    resizes to 224x224, and stores in output_dir to eliminate runtime training bottlenecks.
    """
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(csv_path)
    id_col = "id_code" if "id_code" in df.columns else df.columns[0]
    
    total = len(df) if max_images is None else min(len(df), max_images)
    print(f"Starting offline preprocessing of {total} images into {output_dir}...")

    processed_count = 0
    for i in range(total):
        img_id = str(df.iloc[i][id_col])
        fname = f"{img_id}.png" if not img_id.endswith(".png") else img_id
        dest_path = os.path.join(output_dir, fname)

        if not os.path.exists(dest_path):
            src_path = os.path.join(raw_images_dir, fname)
            if not os.path.exists(src_path):
                alt = os.path.join(raw_images_dir, "train_images", fname)
                if os.path.exists(alt):
                    src_path = alt
                else:
                    continue

            try:
                proc = preprocess_fundus_image(src_path, target_size=target_size)
                cv2.imwrite(dest_path, cv2.cvtColor(proc, cv2.COLOR_RGB2BGR))
                processed_count += 1
            except Exception as e:
                print(f"Error processing {fname}: {e}")
        else:
            processed_count += 1

        if (i + 1) % 500 == 0 or (i + 1) == total:
            print(f"Processed {i + 1}/{total} images...")

    print(f"Completed offline batch preprocessing: {processed_count} images ready.")


def get_dataloaders(
    train_csv: str,
    valid_csv: str,
    raw_images_dir: str = None,
    val_images_dir: str = None,
    preprocessed_dir: str = None,
    batch_size: int = 16,
    num_workers: int = 0,
    filter_to_preprocessed: bool = False,
    max_samples: int = None
):
    """
    Constructs train and validation DataLoader instances.
    Supports separate image directories for training and validation.
    """
    train_dir = raw_images_dir or r"C:\data_set_for_project\train_images"
    val_dir = val_images_dir or r"C:\data_set_for_project\val_images"

    train_dataset = RetinaDataset(
        csv_file=train_csv,
        image_dir=train_dir,
        preprocessed_dir=preprocessed_dir,
        transform=get_transforms(is_train=True),
        filter_to_preprocessed=filter_to_preprocessed,
        max_samples=max_samples
    )

    valid_dataset = RetinaDataset(
        csv_file=valid_csv,
        image_dir=val_dir,
        preprocessed_dir=preprocessed_dir,
        transform=get_transforms(is_train=False),
        filter_to_preprocessed=False,
        max_samples=max_samples // 4 if max_samples else None
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False
    )

    return train_loader, valid_loader


def get_project_dataloaders(
    data_dir: str = r"C:\data_set_for_project",
    batch_size: int = 16,
    num_workers: int = 0,
    max_train_samples: int = None,
    max_val_samples: int = None,
    max_test_samples: int = None
):
    """
    Directly binds to the authentic dataset directory structure in C:\data_set_for_project:
    - Train: C:\data_set_for_project\train_images (2,930 scans) & train_1.csv
    - Val:   C:\data_set_for_project\val_images (366 scans) & valid.csv
    - Test:  C:\data_set_for_project\test_images (366 scans) & test.csv
    """
    train_csv = os.path.join(data_dir, "train_1.csv")
    valid_csv = os.path.join(data_dir, "valid.csv")
    test_csv = os.path.join(data_dir, "test.csv")

    train_img_dir = os.path.join(data_dir, "train_images")
    val_img_dir = os.path.join(data_dir, "val_images")
    test_img_dir = os.path.join(data_dir, "test_images")

    train_ds = RetinaDataset(
        csv_file=train_csv,
        image_dir=train_img_dir,
        transform=get_transforms(is_train=True),
        max_samples=max_train_samples
    )
    val_ds = RetinaDataset(
        csv_file=valid_csv,
        image_dir=val_img_dir,
        transform=get_transforms(is_train=False),
        max_samples=max_val_samples
    )
    test_ds = RetinaDataset(
        csv_file=test_csv,
        image_dir=test_img_dir,
        transform=get_transforms(is_train=False),
        max_samples=max_test_samples
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


# Backward compatibility aliases
crop_retina_circle = crop_fundus_circle
apply_green_clahe = apply_green_channel_clahe
get_dataloader = get_dataloaders


if __name__ == "__main__":
    print("Testing pipeline/dataset.py...")
    # Test with dummy image
    dummy_fundus = np.zeros((512, 512, 3), dtype=np.uint8)
    cv2.circle(dummy_fundus, (256, 256), 220, (180, 80, 20), -1)
    # Add a mock lesion
    cv2.circle(dummy_fundus, (300, 300), 10, (255, 240, 150), -1)

    cropped = crop_fundus_circle(dummy_fundus)
    assert cropped.shape[0] > 0, "Crop failed!"
    enhanced = apply_green_channel_clahe(cropped)
    assert enhanced.shape == cropped.shape, "CLAHE shape mismatch!"

    processed = preprocess_fundus_image(dummy_fundus, target_size=(224, 224))
    assert processed.shape == (224, 224, 3), f"Expected (224, 224, 3), got {processed.shape}"

    # Test transform
    tf = get_transforms(is_train=True)
    out = tf(image=processed)
    assert out["image"].shape == (3, 224, 224), f"Transform output shape mismatch: {out['image'].shape}"

    print("pipeline/dataset.py self-test passed successfully!")
