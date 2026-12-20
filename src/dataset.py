import os 
import numpy as np
import pandas as pd
from PIL import Image
from scipy.sparse.csgraph import connected_components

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
