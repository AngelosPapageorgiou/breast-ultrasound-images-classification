import matplotlib.pyplot as plt
from PIL import Image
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
