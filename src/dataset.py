import os 
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

def create_table(path):
  """Return a table with the path and class of each image, excluding masks."""
  rows = []
  for name in ["benign", "malignant"]:
      folder = os.path.join(path, name)
      for file in sorted(os.listdir(folder)):
          if "mask" not in file:
              img_path = os.path.join(folder,file)
              rows.append((img_path,name))
  
  return pd.DataFrame(rows, columns=["path", "class"])


def compute_similarity(df):
    """Return the similarity between every pair of images (1 = identical)."""
    thumbs = []
    for img_path in df["path"]:
        img = Image.open(img_path)
        small = img.convert("L").resize((64, 64))
        thumbs.append(np.array(small).flatten())
    return np.corrcoef(thumbs)


def add_groups(df, threshold=0.93):
    """Give duplicate images the same group number."""
    df = df.copy()
    similarity = compute_similarity(df)
    _, df["group"] = connected_components(similarity >= threshold, directed=False)
    return df


def remove_conflicts(df):
    """Remove groups that contain both classes."""
    n_classes = df.groupby("group")["class"].nunique()
    bad_groups = n_classes[n_classes > 1].index
    return df[~df["group"].isin(bad_groups)].reset_index(drop=True)

def split_data(df, test_size=0.2, seed=42):
    """Split a table into two parts, keeping groups together."""
    # one row per group
    groups = df.groupby("group", as_index=False)["class"].first()
    first, second = train_test_split(
        groups, test_size=test_size, stratify=groups["class"], random_state=seed
    )
    # go back from groups to images
    df_first = df[df["group"].isin(first["group"])].reset_index(drop=True)
    df_second = df[df["group"].isin(second["group"])].reset_index(drop=True)
    return df_first, df_second

from torch.utils.data import Dataset


class BreastDataset(Dataset):
    """Return each image with its label (0 = benign, 1 = malignant)."""

    def __init__(self, df, transform):
        self.df = df
        self.transform = transform

    def __len__(self):
        return len(self.df) 

    def __getitem__(self, index):
        img = Image.open(self.df["path"][index]).convert("RGB")
        img = ImageOps.pad(img, (224, 224))
        img = self.transform(img)
        label = 1 if self.df["class"][index] == "malignant" else 0
        return img, label


def get_transforms():
    """Return the transforms for training and for evaluation."""
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    
    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])
    
    # no augmentation for validation and test
    eval_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return train_transform, eval_transform
