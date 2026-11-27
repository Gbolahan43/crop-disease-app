# PlantGuard: crop disease classification from leaf images

PlantGuard is a web application that identifies plant leaf diseases from a photograph. A convolutional neural network (CNN) classifies an uploaded leaf image into one of 38 healthy and diseased classes covering 14 crop species. The repository contains the training notebook, the trained model and three Streamlit front-ends.

It accompanies the paper "A convolutional neural network for image-based classification of crop leaf diseases, with emphasis on crops grown in Nigeria" by Abdulbasit Gbolahan Olanrewaju and A. O. Ogunlela, prepared for the Journal of Agricultural Engineering and Technology (JAET). The model, settings and results described here are those reported in the paper.

Live demo: https://crop-disease.streamlit.app/

## Contents

- [Quickstart](#quickstart)
- [Repository layout](#repository-layout)
- [The model](#the-model)
- [Dataset](#dataset)
- [Results](#results)
- [Supported classes](#supported-classes)
- [Retraining](#retraining)
- [GitHub Codespaces and the dev container](#github-codespaces-and-the-dev-container)
- [Limitations](#limitations)
- [Roadmap](#roadmap)
- [Citation](#citation)
- [References](#references)
- [Acknowledgements](#acknowledgements)

## Quickstart

PlantGuard requires Python 3.10 to 3.12 (the notebook was run on 3.12.4). TensorFlow does not yet publish wheels for very new Python releases, so avoid 3.13 and later.

```bash
git clone https://github.com/Gbolahan43/crop-disease-app.git
cd crop-disease-app

python -m venv .venv
# Windows (bash):  source .venv/Scripts/activate
# macOS / Linux:   source .venv/bin/activate
source .venv/bin/activate

pip install -r requirements.txt
```

Run whichever front-end you prefer. All three use the same model and class registry:

```bash
streamlit run plantpredv2.py     # dark theme, single prediction with confidence
streamlit run newplantpred.py    # light "field report" theme, top three candidates
streamlit run plantpred.py       # original minimal interface
```

Open http://localhost:8501, choose Disease Recognition in the sidebar, upload a `.jpg`, `.jpeg` or `.png` leaf image and run the prediction. All paths are resolved relative to the scripts, so they can be launched from any working directory.

The pretrained weights are committed to the repository. Each file is about 60 MB, so the first clone is roughly 120 MB.

## Repository layout

| Path | Purpose |
| --- | --- |
| `plant_classes.py` | Shared registry: the 38 class labels, model and asset paths, input size and label-formatting helpers. All three front-ends import it, so the label order cannot drift between them. |
| `plantpredv2.py` | Dark-theme front-end with a confidence score and a low-confidence warning. This is the one the dev container launches. |
| `newplantpred.py` | Light "field report" front-end that shows the top three ranked candidates with confidence bars. |
| `plantpred.py` | The original minimal interface, with plain widgets and a single prediction. |
| `newplantclassification.ipynb` | Training notebook: data loading, model definitions, training, evaluation, confusion matrix and single-image inference. |
| `newplantdis.keras` | Weights of the model reported in the paper (`model2` in the notebook, trained for 5 epochs). |
| `trainedv3.keras` | Weights of an earlier 10-epoch experiment (`model` in the notebook). Kept for comparison only; it is not the model reported in the paper. |
| `training_hist2v3.json` | Per-epoch accuracy and loss for the 5-epoch model (Table 1 of the paper). |
| `training_histv3.json` | Per-epoch accuracy and loss for the 10-epoch experiment. |
| `home_page.jpg` | Hero image on the app's Home page. |
| `.devcontainer/devcontainer.json` | Codespaces and dev container set-up that launches Streamlit on port 8501. |
| `requirements.txt` | Python dependencies, with lower and upper version bounds. |
| `.gitignore` | Excludes the dataset folders, notebook-generated figures, other checkpoints and the usual Python, Jupyter, Streamlit and operating-system files. |

All three front-ends load `newplantdis.keras` through `BEST_MODEL_PATH` in `plant_classes.py`. To switch every app to a different checkpoint, change that one line.

## The model

The network is a VGG-style CNN built with `tf.keras.Sequential`. It has five convolutional blocks and about 5.0 million trainable parameters.

```
Rescaling(1/255)                          input 128 x 128 x 3
Blocks 1 to 5, with 32, 64, 128, 256 and 512 filters respectively. Each block has:
    Conv2D(3 x 3, same padding, ReLU)  -> BatchNormalization
    Conv2D(3 x 3, valid padding, ReLU) -> BatchNormalization
    MaxPooling2D(2)                       (blocks 1 to 4 only)
GlobalAveragePooling2D (after block 5) -> Flatten
Dense(512, ReLU) -> Dropout(0.5) -> Dense(38, softmax)
```

| Setting | Value |
| --- | --- |
| Parameters | 5,002,310 in total, of which 4,998,342 are trainable |
| Optimiser | Adam, learning rate 0.0001 |
| Loss | Categorical cross-entropy (labels are one-hot) |
| Batch size | 32 |
| Input | 128 x 128 pixel RGB images, bilinear interpolation |
| Epochs | 5 |
| Early stopping and learning-rate scheduling | Not used |
| Random seed | Not fixed |

No pretrained backbone is used, and there is no augmentation during training because the data are already augmented offline.

Inference in the app mirrors training. The image is loaded at 128 x 128, converted to an array, given a batch axis and passed to `predict`, and the class is the `argmax` over the 38 outputs. The rescaling layer is inside the model, so the correct input is raw 0 to 255 pixel values. Do not divide by 255 before predicting.

## Dataset

The data are an offline-augmented version of the PlantVillage collection (Hughes and Salathé, 2015), downloaded from Kaggle: https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset. The original collection is also available at https://github.com/spMohanty/PlantVillage-Dataset.

It holds about 87,000 RGB images of healthy and diseased leaves in 38 classes covering 14 crop species. The data were supplied already divided as follows and loaded in the notebook with `image_dataset_from_directory`:

| Split | Directory | Images | Images per class |
| --- | --- | --- | --- |
| Training | `train/` | 70,295 | 1,642 to 2,022 |
| Validation | `valid/` | 17,572 | 410 to 505 |
| Spot check | `test/` | 33 | not applicable |

The 33 test images were used only to check the prediction pipeline and play no part in the reported metrics. The offline augmentation (reported to include rotation, flipping and colour adjustment) was applied before the split. The images were photographed on uniform backgrounds under controlled conditions.

Expected layout, with one sub-folder per class (labels are inferred from the folder names):

```
train/
  Apple___Apple_scab/
  Apple___Black_rot/
  ...
valid/
  Apple___Apple_scab/
  ...
test/
  PotatoHealthy2.JPG
  ...
```

The image folders are not committed. Download the dataset and place `train/`, `valid/` and `test/` next to the notebook before retraining.

## Results

All figures below are those reported in Section 4 of the paper. They were computed with `model.evaluate()` and scikit-learn's `classification_report` on the 17,572-image validation split.

| Measure | Value |
| --- | --- |
| Training accuracy (full training set, after training) | 98.79% (loss 0.0385) |
| Validation accuracy | 97.67% (loss 0.0736) |
| Macro-averaged precision, recall and F1-score | 0.98, 0.98 and 0.98 |
| Weighted-average precision, recall and F1-score | 0.98, 0.98 and 0.98 |

Per-epoch values from `training_hist2v3.json` are shown below. Keras reports the training figures as running averages during each epoch with dropout active, which is why they differ from the training accuracy measured after training.

| Epoch | Training accuracy | Training loss | Validation accuracy | Validation loss |
| --- | --- | --- | --- | --- |
| 1 | 0.7688 | 0.7882 | 0.9031 | 0.3076 |
| 2 | 0.9224 | 0.2480 | 0.9441 | 0.1734 |
| 3 | 0.9492 | 0.1568 | 0.9464 | 0.1597 |
| 4 | 0.9636 | 0.1117 | 0.9051 | 0.3083 |
| 5 | 0.9733 | 0.0838 | 0.9767 | 0.0736 |

Crop-level accuracy for the five crops reported in the paper is the support-weighted mean of the per-class recall values, so it is accurate to roughly 0.3 percentage points.

| Crop | Classes | Validation images | Accuracy |
| --- | --- | --- | --- |
| Tomato | 10 | 4,585 | 95.3% |
| Bell pepper | 2 | 975 | 98.5% |
| Maize | 4 | 1,829 | 97.2% |
| Potato | 3 | 1,426 | 99.0% |
| Apple | 4 | 1,943 | 97.7% |

The weakest classes are tomato late blight (recall 0.86), maize grey leaf spot (recall 0.91) and potato late blight (precision 0.90). Two confusions account for most of the errors. In 42 cases tomato late blight was predicted as potato late blight, and in 35 cases maize grey leaf spot was predicted as northern leaf blight (with 7 errors in the opposite direction). Both late blights are caused by *Phytophthora infestans*, which probably explains the first.

An earlier 10-epoch experiment (`trainedv3.keras`) ended with a validation accuracy of 88.60% and a validation loss of 0.4288. Its validation accuracy had been 98.24% at epoch 8 and fell by epoch 10, and the weights were saved after that regression. It is not the model reported in the paper.

Read these figures with three caveats:

1. The validation split was also used to monitor training, and there is no untouched test set, so the figures are an optimistic estimate.
2. The images were photographed under controlled conditions. Accuracy on farm photographs will be lower.
3. Augmentation was applied before the split, so near-duplicate images may appear in both the training and validation sets.

## Supported classes

There are 38 labels in `Crop___Condition` form, stored in the exact index order that the model outputs.

| Crop | Classes |
| --- | --- |
| Apple | Apple scab, black rot, cedar apple rust, healthy |
| Blueberry | Healthy |
| Cherry (including sour) | Powdery mildew, healthy |
| Maize (corn) | Cercospora leaf spot (grey leaf spot), common rust, northern leaf blight, healthy |
| Grape | Black rot, esca (black measles), leaf blight (Isariopsis leaf spot), healthy |
| Orange | Huanglongbing (citrus greening) |
| Peach | Bacterial spot, healthy |
| Bell pepper | Bacterial spot, healthy |
| Potato | Early blight, late blight, healthy |
| Raspberry | Healthy |
| Soybean | Healthy |
| Squash | Powdery mildew |
| Strawberry | Leaf scorch, healthy |
| Tomato | Bacterial spot, early blight, late blight, leaf mould, Septoria leaf spot, spider mites (two-spotted spider mite), target spot, yellow leaf curl virus, mosaic virus, healthy |

The class list in `plant_classes.py` must stay in the alphabetical order that `image_dataset_from_directory` infers from the folder names. Reordering it silently mislabels every prediction. The code keeps the dataset's own folder names, including its spelling "Haunglongbing".

### Tips for good predictions

- Use good, even lighting and avoid harsh shadows and glare.
- Fill the frame with a single leaf and focus on the affected area.
- Use a plain background where possible.
- The model knows only the 14 crops above. A different species, a whole plant or a non-leaf photograph still returns one of the 38 labels, because the model cannot say "unknown".

## Retraining

1. Download and extract the dataset so that `train/`, `valid/` and `test/` sit beside the notebook.
2. Install the training extras:

   ```bash
   pip install tensorflow matplotlib pandas seaborn scikit-learn pillow opencv-python jupyter
   ```

3. Open the notebook and run it from top to bottom:

   ```bash
   jupyter lab newplantclassification.ipynb
   ```

   It builds the datasets, defines `model` and `model2`, trains them, saves the checkpoints, writes the histories to JSON, and produces the classification report and confusion matrix.
4. To point the app at a new checkpoint, change `BEST_MODEL_PATH` in `plant_classes.py`.

Training on a CPU is slow. A single `evaluate()` pass over the training set took about 18 minutes (482 ms per step over 2,197 steps) in the original run, so use a GPU where one is available. `ReduceLROnPlateau` and `EarlyStopping` are imported in the notebook but commented out of the `fit()` calls. Enabling them would probably have avoided the regression in the 10-epoch experiment.

## GitHub Codespaces and the dev container

`.devcontainer/devcontainer.json` provisions a Python 3.11 container, installs `requirements.txt` and Streamlit, forwards port 8501 and starts the app when you attach:

```bash
streamlit run plantpredv2.py --server.enableCORS false --server.enableXsrfProtection false
```

Change `postAttachCommand` to launch a different front-end. The CORS and XSRF flags are there only to make the forwarded-port preview work. Do not use them in a real deployment.

## Limitations

These are limits of the model and the data, not bugs.

- The accuracy figure is optimistic. The validation split was also used to monitor training, and there is no independent test set. The model was trained once, for only five epochs.
- PlantVillage images show single leaves under even light on a uniform background. Mohanty et al. (2016) found that a model with 99.35% held-out accuracy fell to just above 31% on images taken under other conditions, and Barbedo (2018) describes the factors behind this gap. The apps apply a 60% confidence floor to flag doubtful predictions, but this cannot remove the problem.
- Augmentation was applied before the train-validation split, so augmented copies of one leaf photograph can fall into both sets and inflate the validation scores.
- The data contain no Nigerian images and no diseases of cassava, yam, rice or groundnut, so the model cannot diagnose many diseases that Nigerian farmers face.
- The classifier is closed-world. The softmax output always names one of the 38 classes, so an off-domain photograph can still receive a confident wrong label.
- The apps report a label and a confidence and refer the user to an agronomist. They give no treatment or dosage advice, and they have not been tested with farmers. Do not use them as the sole basis for pesticide or crop-management decisions.
- Two checkpoints of about 60 MB each are committed without Git LFS, so every clone and every future checkpoint adds to the repository's size.

## Roadmap

- Split the data by source photograph so that near-duplicates cannot cross the train-validation boundary, and hold out a true test set so that the accuracy figure is honest.
- Collect and label field images from Nigerian farms and test the model on them before any claim is made about use by farmers.
- Retrain with `EarlyStopping`, `ReduceLROnPlateau` and a `ModelCheckpoint` on the best validation loss.
- Try transfer learning (EfficientNet or MobileNetV3) for better field-photo generalisation and a smaller model.
- Show the top three candidates in `plantpredv2.py`, as `newplantpred.py` does.
- Add disease-specific treatment guidance behind the label.
- Calibrate the 60% confidence floor against measured out-of-domain photographs instead of choosing it by eye.
- Add a continuous-integration smoke test that imports each app with `streamlit` and `tensorflow` stubbed, so API removals are caught before release.
- Move the checkpoints to Git LFS or a release artefact.

## Citation

If you use this code or the results, please cite the paper (details to be updated on publication):

> Olanrewaju, A. G., & Ogunlela, A. O. (2026). A convolutional neural network for image-based classification of crop leaf diseases, with emphasis on crops grown in Nigeria. Manuscript prepared for the *Journal of Agricultural Engineering and Technology*.

```bibtex
@unpublished{olanrewaju2026plantguard,
  author = {Olanrewaju, Abdulbasit Gbolahan and Ogunlela, A. O.},
  title  = {A convolutional neural network for image-based classification of crop leaf diseases, with emphasis on crops grown in {Nigeria}},
  note   = {Manuscript prepared for the Journal of Agricultural Engineering and Technology},
  year   = {2026}
}
```

## References

- abdallahalidev. (n.d.). *PlantVillage dataset* [Data set]. Kaggle. https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset
- Barbedo, J. G. A. (2018). Factors influencing the use of deep learning for plant disease recognition. *Biosystems Engineering*, 172, 84-91.
- Hughes, D. P., & Salathé, M. (2015). An open access repository of images on plant health to enable the development of mobile disease diagnostics. *arXiv*:1511.08060.
- Mohanty, S. P. (n.d.). *PlantVillage-Dataset* [Data set]. GitHub. https://github.com/spMohanty/PlantVillage-Dataset
- Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. *Frontiers in Plant Science*, 7, 1419. https://doi.org/10.3389/fpls.2016.01419

The paper contains the full reference list.

## Acknowledgements

- The PlantVillage dataset, created by Hughes and Salathé and distributed by Sharada P. Mohanty and others.
- [TensorFlow and Keras](https://www.tensorflow.org) and [Streamlit](https://streamlit.io).

Author: [Gbolahan43](https://github.com/Gbolahan43). Repository: [crop-disease-app](https://github.com/Gbolahan43/crop-disease-app).
