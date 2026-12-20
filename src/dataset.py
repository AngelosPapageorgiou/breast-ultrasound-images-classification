import os 
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt

def create_table(path):
  rows = []
  for name in ["benign", "malignant"]:
      folder = os.path.join(path, name)
      for file in os.listdir(folder):
          if "mask" not in file:
              img_path = os.path.join(folder,file)
              rows.append((img_path,name))
  
  return pd.DataFrame(rows, columns=["path", "class"])
