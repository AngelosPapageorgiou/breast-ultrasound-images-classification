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

def show_samples(df, n):

    fig, axes = plt.subplots(2, n, figsize=(15, 6))
    
    for row, name in enumerate(["benign", "malignant"]):
        sample = df[df["class"] == name].sample(n, random_state=42)
        for col, img_path in enumerate(sample["path"]):
            img = Image.open(img_path)
            axes[row, col].imshow(img)
            axes[row, col].set_title(name)
            axes[row, col].axis("off")
    
    plt.show()
