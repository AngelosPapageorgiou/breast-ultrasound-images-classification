import os 
import pandas as pd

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
