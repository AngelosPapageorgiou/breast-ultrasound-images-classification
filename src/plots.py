import matplotlib.pyplot as plt
from PIL import Image


def show_samples(df, n=4):
    """Show n random images from each class."""
    fig = plt.figure(figsize=(5 * n, 9), layout="constrained")
    top, bottom = fig.subfigures(2, 1)

    for part, name in [(top, "benign"), (bottom, "malignant")]:
        part.suptitle(name, fontsize=24)
        axes = part.subplots(1, n)
        sample = df[df["class"] == name].sample(n, random_state=42)
        for ax, img_path in zip(axes, sample["path"]):
            ax.imshow(Image.open(img_path))
            ax.axis("off")

    plt.show()
