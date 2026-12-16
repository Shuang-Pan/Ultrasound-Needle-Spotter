# Ultrasound Needle Spotter

We estimate the location of a needle from tissue motion in simulated ultrasound. The renderer omits the needle itself. A single Motion U-Net uses ten consecutive images to classify the ultrasound view and locate the target in the last image. It predicts the needle cross-section center in transverse views and the needle tip in longitudinal views.

**On held-out simulation runs, 8,211 of 8,448 in-frame windows (97.19%) had both the correct view and a localization error of 1 mm or less.** These tests measure performance on simulated images only.

## Run the project

```sh
git clone https://github.com/Shuang-Pan/Ultrasound-Needle-Spotter.git
cd Ultrasound-Needle-Spotter
```

### Try a prediction without installing Python

Open [ultrasound_needle_tracking.html](06_local_html/ultrasound_needle_tracking.html) locally in Chrome or Edge. Drop one of the four [test ZIPs](02_data/examples/) onto the page without extracting it. After the first nine frames, compare the predicted circle with the ground-truth cross. Download the annotated video or frame-level CSV. The model runs offline.

### Reproduce the figures and numerical results

Use Python 3.11 in a fresh environment. From the repository root, run

```sh
python -m pip install -r 05_results_analysis/requirements.txt
python 05_results_analysis/plot_results.py
```

The [analysis script](05_results_analysis/plot_results.py) reads the saved [predictions](05_results_analysis/results/test_predictions.csv) and training history. It recomputes distances and success rates, checks the five rows of the [Colab summary](05_results_analysis/results/summary.csv) and writes [figures and metrics](05_results_analysis/figures/). It runs on CPU without Google Drive. To generate fresh predictions on the full test set, use the notebook below.

### Train from scratch or evaluate the checkpoint

1. Obtain read access to the [three data folders](02_data/README.md). The full dataset is about 14 GB. The repository includes a manifest and four examples. Training requires the full dataset for the reported configuration.
2. [Open the training notebook in Colab](https://colab.research.google.com/github/Shuang-Pan/Ultrasound-Needle-Spotter/blob/main/03_unet_training/motion_unet_training.ipynb). Select a GPU runtime. If using copies of the data, change `FOLDERS` in the first code cell. Leave the source switches enabled and split seed at 17.
3. Choose a mode in the first cell, then select **Runtime → Run all** and authorize Drive access. Each execution creates a fresh output folder in your own My Drive. Source archives are read-only.

| Mode | Outcome |
|---|---|
| Audit only | Check archive names, counts and split assignments without downloading image sequences. |
| Evaluate saved model | Leave MODEL_FILE_ID blank and upload [model.pt](04_unet_model/model.pt) when prompted, or provide its Drive file ID. The checkpoint supplies the split and temperature. |
| Train and evaluate | Fit for 100 epochs, select on validation data, calibrate, export model.pt and evaluate the test set. |

Use the exported model.pt for inference. The intermediate training checkpoints have a different structure. GPU implementation and random sampling can affect retraining results. The archived checkpoint and predictions are the reference for the presentation.

## Experimental design

The [data manifest](02_data/manifest.csv) contains 194 original sequences and 1,940 crops. The two views have separate simulations. Matching numeric IDs across views share a split assignment. Each original and all ten of its crops stay together, so a crop of a training sequence cannot enter the test set.

| Partition | Runs per view | Total runs | Purpose |
|---|---:|---:|---|
| Training | 67 | 134 | Update network weights |
| Validation | 10 | 20 | Select the checkpoint |
| Calibration | 10 | 20 | Fit spatial temperature |
| Test | 10 | 20 | Report held-out performance |

The [split file](03_unet_training/split.json) records the 97 numeric IDs. The notebook verifies crop translations against the original images. It uses only windows with in-frame targets for fitting. It retains out-of-frame targets in the test export for auditing.

**Input.** Each original (750 × 562) or crop (512 × 384) is resized to 256 × 192 and normalized to [0, 1]. The ten input channels encode the temporal mean and nine successive frame differences scaled by five. The final-frame annotation supplies the location target. The network receives image information alone.

**Prediction.** A shared encoder feeds a view classifier and a decoder with skip connections. The decoder outputs two heatmaps. During training the true view selects the supervised heatmap. At inference the predicted view selects the heatmap. The model estimates the location from the neighborhood of its peak. [Model details](04_unet_model/README.md) explain the two scores.

**Selection.** Each epoch samples one sequence per run and view, rotating through crops and originals. The validation subset uses the original and first two available crops per run and view. We minimize mean validation error in millimeters plus five times the view error fraction. Epoch 88 scored best. Calibration fitted a spatial temperature of 1.741.

![Training and validation curves](05_results_analysis/figures/training.png)

## Test results

The 20 test runs contribute 220 sequences including crops, with 9,130 prediction windows. We excluded 682 windows whose target was outside the image from the primary metrics. View accuracy was 99.57%. The table reports Euclidean position error in millimeters. Joint success requires both the correct view and an error of at most 1 mm.

| Source and view | In-frame windows | Mean | Median | 95th percentile | Joint success |
|---|---:|---:|---:|---:|---:|
| Original transverse | 415 | 0.331 | 0.309 | 0.654 | 100.00% |
| Original longitudinal | 415 | 0.461 | 0.337 | 1.105 | 93.49% |
| Cropped transverse | 4,139 | 0.219 | 0.195 | 0.455 | 99.93% |
| Cropped longitudinal | 3,479 | 0.703 | 0.356 | 1.024 | 94.05% |
| **All in frame** | **8,448** | **0.436** | **0.253** | **0.793** | **97.19%** |

![Ground truth versus predictions on cropped videos](05_results_analysis/figures/crop.png)

The dashed line marks exact agreement. Crops spread the target across more image positions than the [original videos](05_results_analysis/figures/original.png). The largest errors occur in longitudinal crops. All 36 view mistakes occurred in this group. Some large location errors also occurred with a correct view, so view classification alone cannot establish localization accuracy.

![Error distributions and view confusion matrix](05_results_analysis/figures/errors.png)

Windows overlap, and crops reuse the same tissue motion. Pooled metrics weight runs with more eligible windows more heavily. See the [per-run results](05_results_analysis/results/by_run.csv) and [all-window audit](05_results_analysis/results/evaluation.json). The experiment covers two simulated views at a fixed physical scale. Generalization to other probe angles, real scans or targets outside the field of view remains untested.

## Project files

- [Simulation and rendering background](01_simulation/README.md) and [original simulation notes](simulation_notes.md)
- [Dataset access and annotation conventions](02_data/README.md)
- [Colab training and evaluation](03_unet_training/) and [exported weights](04_unet_model/)
- [Local analysis and saved results](05_results_analysis/)
- [Browser viewer, source and rebuild instructions](06_local_html/README.md)
- [Editable model and results slides](07_presentation_slides/)
- [Milestone 2 archive](Milestone2/) for the earlier project stage
