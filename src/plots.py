import matplotlib.pyplot as plt
from PIL import Image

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
