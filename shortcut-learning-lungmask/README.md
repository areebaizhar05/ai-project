# Lung-mask experiments: shortcut learning in COVID-19 chest X-ray classifiers

CS/CE 351/363 Artificial Intelligence, Habib University, Group 2. Supervisor: Sualeh Ali.

This folder holds the lung-segmentation experiments of the group project. A ConvNeXt-Tiny classifier is trained on the COVID-19 Radiography Database (COVID, Normal, Viral Pneumonia) and tested on a Pakistani chest X-ray set it never saw in training. The runs test whether the model uses parts of the image outside the lungs, and try two architecture fixes.

## Files

| Path | Contents |
|---|---|
| `notebook_shortcut_fix.ipynb` | The one notebook. Every run below comes from it. |
| `results/summary_all_runs.csv` | All metrics for all runs in one table |
| `results/0*_*/` | The results JSON of each run, plus input-check images |
| `results/segmentation/` | U-Net summary (Dice, QC thresholds, mask-shape control) and mask QC images |
| `results/split/` | The fixed 70/15/15 train/val/test split (seed 42) |
| `figures/` | Report figures |

## How to run

1. Open the notebook on Kaggle with a GPU (T4 or P100).
2. Add two datasets:
   - [COVID-19 Radiography Database](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database)
   - [COVID-19 Pakistani patients X-ray dataset](https://www.kaggle.com/datasets/muhammadshahbazkhan/covid19-pakistani-patients-xray-image-dataset)
3. Set `MODE` and `ARCH` in the config cell, keep `MITIGATE=False`, then run all cells.

| Run | `MODE` | `ARCH` | What the model sees in training |
|---|---|---|---|
| Baseline | `full` | `standard` | Whole X-ray |
| Lung-only | `lungmask` | `standard` | Lungs only, everything else black |
| Lung-masked | `lungmasked` | `standard` | Everything except the lungs (shortcut test) |
| Gradient reversal | `full` | `grl` | Whole X-ray, plus a detector head on non-lung features whose gradient is reversed |
| Lung pooling | `full` | `lungpool` | Whole X-ray, final features averaged with lung-mask weights |

The notebook trains the lung U-Net (ResNet-34 encoder) first and saves `lung_masks.npz`. That file is not in the repo because the notebook rebuilds it.

Shared settings: AdamW (lr 1e-4, weight decay 0.05), cosine schedule, up to 8 epochs, batch 32, early stopping with patience 3, class weights (COVID 1.40, Normal 0.50, Viral Pneumonia 3.75), rotation within 7 degrees, seed 42.

## Results

### Radiography test set (2,273 images), accuracy / macro-F1

Each model was also tested on inputs it was not trained on. Bold marks the input it was trained on.

| Run | Full image | Border only | Lungs hidden | Lungs only |
|---|---|---|---|---|
| Baseline | **0.990 / 0.987** | 0.744 / 0.721 | not run | not run |
| Lung-only, run 1 | 0.598 / 0.630 | 0.258 / 0.230 | not run | **0.971 / 0.965** |
| Lung-only, run 2 | 0.407 / 0.472 | 0.264 / 0.259 | 0.249 / 0.190 | **0.967 / 0.964** |
| Lung-masked | 0.972 / 0.946 | 0.966 / 0.950 | **0.988 / 0.983** | 0.243 / 0.147 |
| Gradient reversal | **0.983 / 0.978** | 0.821 / 0.577 | 0.773 / 0.488 | 0.477 / 0.554 |
| Lung pooling | **0.989 / 0.986** | 0.844 / 0.815 | 0.930 / 0.897 | 0.401 / 0.447 |

Always answering Normal gives 0.673 accuracy and 0.268 macro-F1.

### Pakistani external set (450 images: 390 COVID, 60 Normal)

| Run | Accuracy | Balanced accuracy | COVID found (of 390) | Normal found (of 60) | Macro-F1 |
|---|---|---|---|---|---|
| Always answer COVID | 0.867 | 0.500 | 390 | 0 | 0.464 |
| Baseline | 0.782 | 0.458 | 351 | 1 | 0.452 |
| Lung-only, run 1 | 0.816 | 0.527 | 359 | 8 | 0.531 |
| Lung-only, run 2 | 0.809 | 0.495 | 360 | 4 | 0.491 |
| Lung-masked | 0.713 | not saved | not saved | not saved | 0.440 |
| Gradient reversal | 0.804 | 0.521 | 354 | 8 | 0.524 |
| Lung pooling | 0.791 | 0.456 | 356 | 0 | 0.446 |

Balanced accuracy of 0.5 is chance. Accuracy is misleading here because 87% of the images are COVID.

### Lung segmentation

- Best validation Dice 0.991. Test Dice: 0.994 Normal, 0.988 COVID, 0.985 Viral Pneumonia.
- Quality flags: 3.2% of Radiography test masks and 19.3% of Pakistani masks (87 of 450).
- Mask-shape control: a logistic regression on the masks alone (32 × 32) predicts the class with 0.770 balanced accuracy (chance 0.333). The lung outline itself carries label information.

## Main findings

1. A strong shortcut exists. With the lungs hidden, the model still reaches 0.988 accuracy.
2. Gradient reversal cuts border reliance (border-only macro-F1 0.721 to 0.577) at a small cost (0.987 to 0.978).
3. Lung pooling does not work. Its features still see outside the lungs through large receptive fields.
4. No run fixes the Pakistani set. Every model calls almost all Normal images COVID.

## Notes

- Lung-only run 1 came from an earlier version of this notebook with the same settings. Its JSON was not downloaded. Its file was transcribed from the notebook printout. Run 2 is the complete JSON from this notebook.
- The two lung-only runs differ (8 vs 4 Normal found), which shows run-to-run noise. All other runs use one seed.
- The lung-masked run was saved by an older notebook version without balanced accuracy.
- In `summary_all_runs.csv`, the `full_image_*` columns are the model fed full images. For lung-only that is not its training input.
