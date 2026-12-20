import os 
import numpy as np
import pandas as pd
from PIL import Image, Image0ps
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

def create_table(path):
  """Return a table with the path and class of each image, excluding masks."""
  rows = []
  for name in ["benign", "malignant"]:
      folder = os.path.join(path, name)
      for file in os.listdir(folder):
          if "mask" not in file:
              img_path = os.path.join(folder,file)
              rows.append((img_path,name))
  
  return pd.DataFrame(rows, columns=["path", "class"])


def add_groups(df, threshold=0.93):
    """Give duplicate images the same group number."""
    df = df.copy()
    thumbs = []
    for img_path in df["path"]:
        img = Image.open(img_path)
        small = img.convert("L").resize((64, 64))
        thumbs.append(np.array(small).flatten())
    corr = np.corrcoef(thumbs)
    _, df["group"] = connected_components(corr >= threshold, directed=False)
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
        return len(self.df)                      # number of images

    def __getitem__(self, index):
        img = Image.open(self.df["path"][index]).convert("RGB")
        img = ImageOps.pad(img, (224, 224))
        img = self.transform(img)
        label = 1 if self.df["class"][index] == "malignant" else 0                    # 1 if malignant, else 0
        return img, label
