import os
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from torchvision.datasets import OxfordIIITPet
from sklearn.model_selection import train_test_split

SEED = 42
IMG_SIZE = 128
N_CLASES = 37
EMBEDDING_DIM = 128
BATCH_SIZE = 64


def seed_everything(seed=SEED):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


NORM_TRANSFORM = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])


def get_transforms(img_size=IMG_SIZE):
    train_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        T.ToTensor(),
        NORM_TRANSFORM
    ])
    det_train_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        T.ToTensor(),
        NORM_TRANSFORM
    ])
    eval_tf = T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        NORM_TRANSFORM
    ])
    return train_tf, det_train_tf, eval_tf


def cargar_split_oficial(root_dir, txt_filename):
    root_dir = Path(root_dir)
    split_path = root_dir / "annotations" / txt_filename
    xml_dir = root_dir / "annotations" / "xmls"
    img_dir = root_dir / "images"

    registros = []
    with open(split_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if not parts:
                continue
            name = parts[0]
            cls_id = int(parts[1]) - 1
            species_id = int(parts[2])
            img_path = img_dir / f"{name}.jpg"
            xml_path = xml_dir / f"{name}.xml"

            box = None
            if xml_path.exists():
                try:
                    tree = ET.parse(xml_path)
                    root = tree.getroot()
                    w_orig = float(root.find("size/width").text)
                    h_orig = float(root.find("size/height").text)
                    bnd = root.find("object/bndbox")
                    x1 = float(bnd.find("xmin").text) / w_orig
                    y1 = float(bnd.find("ymin").text) / h_orig
                    x2 = float(bnd.find("xmax").text) / w_orig
                    y2 = float(bnd.find("ymax").text) / h_orig
                    xc, yc = (x1 + x2) / 2.0, (y1 + y2) / 2.0
                    bw, bh = (x2 - x1), (y2 - y1)
                    if bw > 0.01 and bh > 0.01:
                        box = (xc, yc, bw, bh)
                except Exception:
                    box = None

            if img_path.exists():
                registros.append({
                    "name": name,
                    "img_path": str(img_path),
                    "cls_id": cls_id,
                    "species": "Gato" if species_id == 1 else "Perro",
                    "box": box
                })
    return pd.DataFrame(registros)


def preparar_dataframes(root="./data", seed=SEED):
    _ = OxfordIIITPet(root=root, split="trainval", download=True)
    _ = OxfordIIITPet(root=root, split="test", download=True)

    pet_dir = Path(root) / "oxford-iiit-pet"
    df_trainval = cargar_split_oficial(pet_dir, "trainval.txt")
    df_test_oficial = cargar_split_oficial(pet_dir, "test.txt")

    ds_ref = OxfordIIITPet(root=root, split="trainval", download=False)
    idx_to_class = {i: c for i, c in enumerate(ds_ref.classes)}

    df_train, df_val = train_test_split(
        df_trainval, test_size=0.20, stratify=df_trainval["cls_id"], random_state=seed
    )
    df_query, df_gallery = train_test_split(
        df_test_oficial, test_size=0.80, stratify=df_test_oficial["cls_id"], random_state=seed
    )
    return df_train, df_val, df_test_oficial, df_query, df_gallery, idx_to_class


class PetUnifiedDataset(Dataset):
    def __init__(self, df, transform=None, require_box=False, is_det_train=False):
        if require_box:
            df = df[df["box"].notna()].reset_index(drop=True)
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.is_det_train = is_det_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["img_path"]).convert("RGB")
        cls_id = int(row["cls_id"])
        xc, yc, bw, bh = row["box"] if row["box"] is not None else (0.5, 0.5, 0.8, 0.8)

        if self.is_det_train and torch.rand(1).item() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
            xc = 1.0 - xc

        if self.transform:
            img_t = self.transform(img)
        else:
            img_t = T.ToTensor()(img.resize((IMG_SIZE, IMG_SIZE)))

        box_t = torch.tensor((xc, yc, bw, bh), dtype=torch.float32)
        return img_t, cls_id, box_t, row["img_path"]
