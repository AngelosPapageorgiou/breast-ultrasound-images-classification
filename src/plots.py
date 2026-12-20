import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
import math

def show_samples(df, n):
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

def show_similar_pairs(df, similarity, levels=(0.87, 0.90, 0.93, 0.95, 0.97)):
    """Show the two image pairs closest to each similarity level."""
    pairs = np.argwhere(np.triu(similarity, k=1) >= 0.85)
    scores = np.array([similarity[i, j] for i, j in pairs])

    fig, axes = plt.subplots(len(levels), 4, figsize=(16, 18), layout="constrained")
    for row, level in enumerate(levels):
        nearest = np.argsort(abs(scores - level))[:2]
        images = pairs[nearest].flatten()
        for ax, k in zip(axes[row], images):
            ax.imshow(Image.open(df["path"][k]))
            ax.set_title(f"similarity {level:.2f} - image {k}")
            ax.axis("off")
    plt.show()

def show_conflicts(df, similarity, threshold=0.93, n=4):
    """Show n pairs of duplicate images that have different classes."""
    pairs = np.argwhere(np.triu(similarity, k=1) >= threshold)
    conflicts = [(i, j) for i, j in pairs if df["class"][i] != df["class"][j]]

    fig, axes = plt.subplots(2, n, figsize=(4 * n, 7), layout="constrained")
    fig.suptitle(f"Duplicate pairs with different labels: {len(conflicts)}", fontsize=20)
    for column, (i, j) in enumerate(conflicts[:n]):
        for ax, k in zip(axes[:, column], [i, j]):
            ax.imshow(Image.open(df["path"][k]))
            ax.set_title(f"{df['class'][k]} - image {k}")
            ax.axis("off")
    plt.show()

def plot_history(history):
    """Plot the losses and the validation AUC, and return the best epoch."""
    history.plot(x="epoch", y=["train_loss", "val_loss"])
    history.plot(x="epoch", y="val_auc")
    plt.show()

    return history.loc[history["val_auc"].idxmax()]



def plot_confusion_matrix(labels, probs, title, threshold=0.5):
    """Plot the confusion matrix for the given malignant probabilities."""
    preds = [1 if p >= threshold else 0 for p in probs]
    ConfusionMatrixDisplay.from_predictions(
        labels, preds, display_labels=["benign", "malignant"], colorbar=False
    )
    plt.title(title)
    plt.show()

def show_missed_cancers(df, probs, title, threshold=0.5):
    """Show every malignant image that the model classified as benign."""
    df = df.copy()
    df["prob"] = probs
    missed = df[(df["class"] == "malignant") & (df["prob"] < threshold)]
    missed = missed.sort_values("prob")

    if missed.empty:
        print(f"{title}: no missed cancers")
        return

    rows = math.ceil(len(missed) / 4)
    fig = plt.figure(figsize=(20, 5 * rows), layout="constrained")
    fig.suptitle(f"{title} - missed cancers: {len(missed)}", fontsize=24)

    for position, (index, row) in enumerate(missed.iterrows(), start=1):
        ax = fig.add_subplot(rows, 4, position)
        ax.imshow(Image.open(row["path"]))
        ax.set_title(f"image {index}, malignant prob. {row['prob']:.2f}", fontsize=16)
        ax.axis("off")

    plt.show()
