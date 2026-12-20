# Breast Ultrasound Classification: Benign or Malignant?

An introductory deep learning project in PyTorch. Given a breast ultrasound image, the model predicts whether the tumor is benign or malignant.

**Educational project. Not intended for clinical use**

## Results

Test set: 129 images (82 benign, 47 malignant).

| Model | AUC | Sensitivity | Specificity | Accuracy |
|---|---|---|---|---|
| Simple CNN (from scratch) | 0.759 | 0.511 | 0.793 | 0.690 |
| **ResNet18 (pretrained)** | **0.969** | **0.851** | **0.927** | **0.899** |
| Inception v3 (pretrained) | 0.933 | 0.894 | 0.805 | 0.837 |
| Ensemble (ResNet18 + Inception v3) | 0.968 | 0.915 | 0.927 | 0.922 |

- **Sensitivity** is the share of cancers that were found. **Specificity** is the share of benign tumors that were recognized as benign.
- **ResNet18 (in bold) is the main model.** It was chosen on the validation set, where it missed no cancers and had the fewest false alarms of the pretrained models.
- **The ensemble did best on the test set.** It averages the probabilities of ResNet18 and Inception v3, and it found 3 more cancers than ResNet18 with the same number of false alarms. The AUC is the same and the difference is only 3 images, so it is promising but not conclusive. We did not switch to it, because that would mean choosing a model based on the test set.
- **Transfer learning made the biggest difference.** The small CNN missed about half of the cancers.

## Data

The public [BUSI dataset](https://www.kaggle.com/datasets/sabahesaraki/breast-ultrasound-images-dataset): 437 benign and 210 malignant images. The normal images are not used, and the lesion masks are not used for training.

### Cleaning

The dataset contains duplicate images, a problem also reported by [Pawłowska et al. (2023)](https://doi.org/10.1016/j.dib.2023.109247). If copies of the same image end up in both the training and the test set, the results look better than they really are.

1. Every image was compared with every other image, using the correlation of 64x64 thumbnails.
2. Images with a similarity of at least 0.93 were put in the same group. The threshold was chosen by looking at pairs of images at different similarity levels.
3. Nine pairs of near-identical images had **opposite labels**. Since we cannot know which label is correct, every group with conflicting labels was removed (15 images).

![Duplicate images with different labels](images/conflicting_labels.png)

The remaining 632 images were split into train (404), validation (99) and test (129). Each group stays in a single split.

## Method

- **Preprocessing:** images are padded to a square and resized to 224x224, so the shape of the lesion does not change.
- **Augmentation (training only):** horizontal flip, small rotation, shift, zoom, brightness and contrast. There is no vertical flip, because the acoustic shadow always falls below the lesion.
- **Class imbalance:** mistakes on malignant images count about twice as much in the loss.
- **Training:** the version with the best validation AUC is kept, with early stopping after 10 epochs without improvement.

## Where does the model look?

Grad-CAM shows which areas pushed the prediction towards malignant. The green line is the lesion outline from the dataset, which the model never saw.

![Grad-CAM for ResNet18](images/gradcam_resnet18.png)

In these validation examples ResNet18 focuses on the lesion, with or without measurement marks. This is not true for every image: in some cases the heatmap peaks outside the lesion.

## Limitations

- **Small test set.** With 47 malignant images, the 85% sensitivity of ResNet18 has a 95% confidence interval of about 72% to 93%. The differences between the pretrained models are too small to name a clear winner.
- **Results change between training runs.** The models were trained twice. The test AUC of the pretrained models changed by less than 0.02, but their sensitivity changed by up to 9 percentage points.
- **No patient IDs.** Different images of the same patient may appear in more than one split.
- **Some duplicates may remain** below the similarity threshold.
- **One data source.** The models were not tested on images from another dataset.

## Project structure

```
├── cnn_project.ipynb    # full analysis with results
├── images/              # figures used in this README
└── src/
    ├── dataset.py       # loading, duplicates, splitting, transforms
    ├── models.py        # Simple CNN, ResNet18, Inception v3
    ├── training.py      # training loop, early stopping, metrics
    ├── plots.py         # figures
    └── gradcam.py       # Grad-CAM heatmaps
```

## References

- Al-Dhabyani W., Gomaa M., Khaled H., Fahmy A. (2020). Dataset of breast ultrasound images. *Data in Brief*, 28, 104863. https://doi.org/10.1016/j.dib.2019.104863
- Pawłowska A., Karwat P., Żołek N. (2023). Letter to the Editor. Re: "Dataset of breast ultrasound images". *Data in Brief*, 48, 109247. https://doi.org/10.1016/j.dib.2023.109247
