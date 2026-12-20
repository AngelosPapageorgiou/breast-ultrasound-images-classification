from glob import glob

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn import functional as F


def load_mask(img_path):
    """Return the lesion mask of an image, with the same padding as the image."""
    mask = np.zeros((224, 224), dtype=bool)
    for mask_path in glob(img_path.replace(".png", "_mask*.png")):
        part = ImageOps.pad(Image.open(mask_path).convert("L"), (224, 224))
        mask = mask | (np.array(part) > 127)
    return mask


def grad_cam(model, layer, image):
    """Return a heatmap (0 to 1) of the areas that push the prediction towards malignant."""
    model.eval()
    saved = {}
    hook = layer.register_forward_hook(lambda module, inputs, output: saved.update(features=output))
    benign_score, malignant_score = model(image.unsqueeze(0))[0]
    hook.remove()

    features = saved["features"]
    gradients = torch.autograd.grad(malignant_score - benign_score, features)[0]
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    heatmap = F.relu((weights * features).sum(dim=1, keepdim=True))

    heatmap = F.interpolate(heatmap, size=(224, 224), mode="bilinear")[0, 0]
    heatmap = heatmap / (heatmap.max() + 1e-8)
    return heatmap.detach().cpu().numpy()


def show_grad_cam(model, layer, dataset, indices):
    """Show images with the lesion outline (top) and the Grad-CAM heatmap (bottom)."""
    device = next(model.parameters()).device
    fig, axes = plt.subplots(2, len(indices), figsize=(5 * len(indices), 10), layout="constrained")

    for column, index in enumerate(indices):
        img_path = dataset.df["path"][index]
        picture = ImageOps.pad(Image.open(img_path).convert("L"), (224, 224))
        heatmap = grad_cam(model, layer, dataset[index][0].to(device))

        for ax in axes[:, column]:
            ax.imshow(picture, cmap="gray")
            ax.contour(load_mask(img_path), levels=[0.5], colors="lime")
            ax.axis("off")
        axes[0, column].set_title(f"{dataset.df['class'][index]} - image {index}", fontsize=16)
        axes[1, column].imshow(heatmap, cmap="jet", alpha=0.4)

    plt.show()

def lesion_hit_rate(model, layer, dataset):
    """Return how often the hottest point is inside the lesion, and the rate expected by chance."""
    device = next(model.parameters()).device
    hits, areas = [], []

    for index in dataset.df.index[dataset.df["class"] == "malignant"]:
        mask = load_mask(dataset.df["path"][index])
        heatmap = grad_cam(model, layer, dataset[index][0].to(device))
        hottest = np.unravel_index(heatmap.argmax(), heatmap.shape)
        hits.append(mask[hottest])
        areas.append(mask.mean())

    return np.mean(hits), np.mean(areas)
