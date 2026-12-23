<p align="center">
  <img src="assets/banner.svg" alt="Traffic Sign Recognition - German Traffic Sign Recognition Benchmark" width="100%">
</p>

<p align="center">
  <b>Ibrahim Mohamed Mahrous</b> · Epsilon AI Deep Learning Final Project
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow">
  <img src="https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white" alt="Keras">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas">
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="Scikit-learn">
</p>

<p align="center">
  <a href="#overview">Overview</a> &nbsp;|&nbsp;
  <a href="#dataset">Dataset</a> &nbsp;|&nbsp;
  <a href="#experiments">Experiments</a> &nbsp;|&nbsp;
  <a href="#results">Results</a> &nbsp;|&nbsp;
  <a href="#grad-cam">Grad-CAM</a> &nbsp;|&nbsp;
  <a href="#deployment">Deployment</a>
</p>

<p align="center">
  <a href="https://github.com/imahrous13/traffic-sign-recognition"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub Repository"></a>
  <a href="https://traffic-sign-recognitions.streamlit.app/"><img src="https://img.shields.io/badge/Live%20Application-Open-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Open Live Streamlit Application"></a>
  <a href="notebook.ipynb"><img src="https://img.shields.io/badge/Jupyter%20Notebook-Open-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Open Jupyter Notebook"></a>
  <a href="presentation.pptx"><img src="https://img.shields.io/badge/Presentation-Open-B7472A?style=for-the-badge&logo=microsoftpowerpoint&logoColor=white" alt="Open Presentation"></a>
  <img src="https://img.shields.io/badge/Video%20Walkthrough-Coming%20Soon-6b7c85?style=for-the-badge&logo=youtube&logoColor=white" alt="Video Walkthrough - Coming Soon">
</p>

## Overview

I classify cropped RGB images from the German Traffic Sign Recognition Benchmark (GTSRB) into 43 classes.
The model expects one cropped sign. It does not detect signs in full road scenes.

This project includes the executed notebook, nine experiments, two trained models, evaluation results, Grad-CAM explanations, and a Streamlit application.
E8 is the selected model. E7 is an alternative deployable model.

<p align="center">
  <img src="assets/stats.svg" alt="E8 performance: 97.92% test accuracy, 96.10% macro F1, 43 classes, 9 experiments" width="100%">
</p>

## Application Preview

<p align="center">
  <img src="assets/app_preview.png" alt="Streamlit Traffic Sign Recognition application" width="860">
</p>

The app supports E8 and E7, image upload, six saved samples, top-three predictions, inference time, dataset and experiment views, and model-specific Grad-CAM.

## Project Workflow

```mermaid
flowchart LR
    A[GTSRB Dataset] --> B[Quality Checks]
    B --> C[Preprocessing]
    C --> D[Training<br/>9 Experiments]
    D --> E[Evaluation]
    E --> F[Grad-CAM]
    F --> G[Streamlit]

    classDef accent fill:#0e2430,stroke:#2aa198,stroke-width:2px,color:#ffffff;
    class A,B,C,D,E,F,G accent;
```

## Dataset

GTSRB contains 43 classes, 39,209 training images, and 12,630 test images.
I resize images to 64 x 64 RGB pixels with PIL bilinear interpolation, convert them to float32, and divide by 255.0.

E7 includes an internal `Rescaling(scale=2.0, offset=-1.0)` layer.
Both models receive the same 0 to 1 input. I do not apply MobileNetV2 preprocessing again.

### Data Preparation

- I split training data by physical sign track: 31,380 training images and 7,829 validation images.
- The split has no overlapping sign tracks.
- The official training and test sets share eight exact duplicate images. All eight are class 14 (Stop) from training track 00023.
- I keep the official test set unchanged and also report a duplicate-excluded score.
- I apply augmentation only during training. I exclude flips because a mirrored sign can change meaning.
- I calculate class weights from training labels only.
- Classes 0, 19, and 37 are the smallest pre-split training classes with 210 images each.

The notebook downloads the GTSRB archives from ERDA when local data is missing.
The Streamlit app uses six saved images in [samples/](samples/).

### Dataset Source and Citation

- Official dataset page: [German Traffic Sign Recognition Benchmark](https://benchmark.ini.rub.de/gtsrb_dataset.html) (redirects to the official [GermanTrafficSignBenchmarks](https://github.com/houbensebastian/GermanTrafficSignBenchmarks) page)
- Official archive folder: [GTSRB archives on ERDA](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/)

<details>
<summary><b>Dataset citations</b></summary>

J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, "The German Traffic Sign Recognition Benchmark: A multi-class classification competition," in *Proceedings of the IEEE International Joint Conference on Neural Networks*, pp. 1453-1460, 2011.

J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, "Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition," *Neural Networks*, vol. 32, pp. 323-332, 2012. [https://doi.org/10.1016/j.neunet.2012.02.016](https://doi.org/10.1016/j.neunet.2012.02.016)

</details>

## Experiments

I compare nine experiments by validation accuracy, validation macro F1, training time, and parameter count.
I use validation macro F1 as the primary selection metric because it gives equal weight to every class.

| ID | Model or change | Epochs | Validation accuracy | Validation macro F1 | Training time |
| --- | --- | ---: | ---: | ---: | ---: |
| **E8 (selected)** | **Improved CNN, augmentation, batch 32** | **12** | **99.07%** | **98.47%** | **156.5 s** |
| E4 | Improved CNN, augmentation, batch 64 | 12 | 99.18% | 98.44% | 112.7 s |
| E2 | Improved CNN | 12 | 98.66% | 97.44% | 103.5 s |
| E9 | Improved CNN, ELU activation | 9 | 98.42% | 97.07% | 88.5 s |
| E3 | Improved CNN, learning rate 0.0003 | 12 | 97.64% | 96.09% | 103.7 s |
| E5 | Improved CNN, class weights | 9 | 97.32% | 96.03% | 79.2 s |
| E7 | MobileNetV2, fine-tuned | 15 | 96.60% | 95.92% | 219.5 s |
| E1 | Basic CNN baseline | 8 | 93.31% | 90.71% | 43.4 s |
| E6 | MobileNetV2, frozen | 10 | 52.04% | 44.77% | 64.0 s |

E8 has the highest validation macro F1 (98.47%).
E4 has slightly higher validation accuracy (99.18% vs 99.07%) and a slightly lower validation macro F1 (98.44%).
I select E8 because macro F1 is the primary criterion.
The difference is only 0.03 percentage points in macro F1. One run does not prove that E8 is consistently better than E4.

## Results

### Official E8 Test Results

| Metric | E8 result |
| --- | ---: |
| Test accuracy | 97.92% |
| Macro precision | 97.11% |
| Macro recall | 95.85% |
| Macro F1 | 96.10% |
| Weighted F1 | 97.87% |
| Test loss | 0.0937 |
| Correct predictions | 12,367 of 12,630 |
| Incorrect predictions | 263 |

After I remove the eight exact duplicates, the remaining 12,622 test images keep 97.92% accuracy and 96.10% macro F1 at two decimal places when expressed as percentages.
All eight duplicate images are classified correctly.
This check does not remove every possible source of leakage.

Official test metrics are reported for E8 only.
E7 has validation results only.

<p align="center">
  <img src="assets/training_curves.png" alt="E8 training and validation accuracy and loss curves" width="820">
</p>

E8 has 99.83% training accuracy and 99.07% validation accuracy.
The training-validation gap is 0.76 percentage points. Test accuracy is 1.15 percentage points below validation accuracy.
The curves show no strong evidence of substantial overfitting or underfitting.

<p align="center">
  <img src="assets/class_distribution.png" alt="Training and test images per GTSRB class" width="880">
</p>

<p align="center">
  <img src="assets/model_comparison.png" alt="Validation scores and training time for nine experiments" width="880">
</p>

### Key Findings

- E8 is the selected model with 98.47% validation macro F1 and 97.92% official test accuracy.
- E1 overfits. E4 augmentation improves validation scores over E2.
- Lower learning rate in E3 and class weights in E5 do not improve validation macro F1 over their baselines.
- Frozen MobileNetV2 (E6) performs poorly. Fine-tuning (E7) raises validation accuracy from 52.04% to 96.60%.
- E8 and E4 are close. Macro F1 is lower than weighted F1, so small classes have weaker performance.

## Grad-CAM

I use Grad-CAM to show which image regions support the predicted class.
The app computes gradients from the pre-softmax logit of the predicted class.
Both models keep their original weights, layers, and softmax behavior.

- **E8:** primary layer `last_conv` (8 x 8); fallback `conv2d_19` (16 x 16) when the final layer has no positive activation.
- **E7:** primary layer `mobilenetv2/out_relu` (2 x 2); fallback `block_16_project`.

The app checks gradient connectivity, finite gradients, finite heatmaps, positive activation, and agreement between softmax logits and model predictions.

<p align="center">
  <img src="assets/gradcam_examples.png" alt="Grad-CAM examples for correct and incorrect test predictions" width="520">
</p>

Three of the four notebook examples have valid heatmaps.
The correct Speed 80 example has no positive activation at the final layer, so the notebook shows only the original image.
Grad-CAM maps are coarse at 64 x 64 resolution and do not prove the model's reasoning.

## Error Analysis

<p align="center">
  <img src="assets/error_analysis.png" alt="Most confident incorrect test predictions for E8" width="760">
</p>

The model makes 263 incorrect predictions out of 12,630 test images.
High confidence does not guarantee a correct prediction.

| True class | Predicted class | Count |
| --- | --- | ---: |
| Bumpy road | Road work | 27 |
| Speed limit (60km/h) | Speed limit (80km/h) | 27 |
| Beware of ice/snow | Slippery road | 18 |
| Pedestrians | Right-of-way at the next intersection | 17 |
| Pedestrians | Double curve | 13 |

### Class-Specific Generalization

Pedestrians have 100% training recall, 100% validation recall, 50% test recall, and 100% precision.
The model classifies 30 of 60 pedestrian signs correctly.
All 30 missed signs are predicted as Right-of-way at the next intersection (17) or Double curve (13).

Beware of ice/snow falls from 94.44% validation recall to 73.33% test recall.
Bumpy road falls from 100% validation recall to 77.50% test recall.
The test set may contain different sign tracks or capture conditions.
These results do not prove distribution shift or overfitting.

## Model Architectures

| Architecture | Use | Key components | Parameters |
| --- | --- | --- | ---: |
| Basic CNN | E1 baseline | Two convolution blocks, Max Pooling, Flatten, Dense, Softmax | 2,122,219 |
| Improved CNN | E2-E5, E8, E9 | Four convolution layers, Batch Normalization, Max Pooling, Dropout, Dense, Softmax | 777,835 |
| Fine-tuned MobileNetV2 | E7, alternative model | ImageNet base, internal Rescaling, Global Average Pooling, Dropout, Softmax classifier | 2,313,067 |

E8 is an Improved CNN with augmentation, batch size 32, and 777,835 parameters.
E7 is the fine-tuned MobileNetV2 model.

## Limitations

- The classifier expects one cropped sign. It cannot detect signs in full road scenes.
- The input is 64 x 64 pixels, so small signs can lose detail.
- The model predicts only the 43 GTSRB classes and cannot reject unknown signs.
- Overall accuracy can hide weak minority-class recall.
- Grad-CAM maps are coarse and may have no positive activation at the final layer.
- E7 has validation scores only.
- Strong GTSRB performance does not guarantee similar performance on external images.
- I evaluate one run per experiment, so small score differences do not establish stable superiority.

## Deployment

The Streamlit app in [app.py](app.py) has five tabs: Recognize, Grad-CAM, Experiments, Dataset, and Test results.

- E8 is the default model. The app also supports E7.
- Users can upload one cropped sign or use one of six samples in [samples/](samples/).
- The app shows the selected model, predicted class, confidence, inference time, and top three predictions.
- If one model file is missing, the available model stays functional and the app names the missing file.
- The app uses [samples/](samples/) and does not need `data/`.

### Streamlit Installation

Target Python version: **3.13**.

Run these commands in PowerShell from the project folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install streamlit==1.68.0 tensorflow==2.22.0 keras==3.15.1
python -m pip install pillow==13.0.0 numpy==2.4.6 pandas==3.1.1
python -m streamlit run app.py
```

## Notebook Dependencies and Reproduction

The notebook also requires `matplotlib`, `seaborn`, `scikit-learn`, and `IPython`.
[requirements.txt](requirements.txt) contains all pinned project dependencies.

<details>
<summary><b>Reproduce the notebook</b></summary>

1. Install all dependencies:

   ```powershell
   python -m pip install -r requirements.txt
   ```

2. Open [notebook.ipynb](notebook.ipynb) in Google Colab or Jupyter. A GPU is recommended.
3. Run the cells in order. The notebook downloads the GTSRB archives from ERDA when `data/` is missing.
4. The notebook checks the data, creates the track-level split, trains nine experiments, evaluates E8, and saves the model and preprocessing artifacts.

The notebook uses seed 42 and enables deterministic TensorFlow operations where supported.
Hardware and software versions can still affect results.
The saved E8 model reloads with zero maximum probability difference on the first 1,000 test images.

</details>

## Repository Structure

<details>
<summary><b>Repository tree and file guide</b></summary>

```text
traffic-sign-recognition/
├── .gitignore
├── README.md
├── app.py
├── notebook.ipynb
├── presentation.pptx
├── requirements.txt
├── class_names.json
├── preprocessing_config.json
├── assets/
│   ├── app_preview.png
│   ├── banner.svg
│   ├── class_distribution.png
│   ├── error_analysis.png
│   ├── gradcam_examples.png
│   ├── model_comparison.png
│   ├── social_preview.png
│   ├── stats.svg
│   └── training_curves.png
├── models/
│   ├── best_model.keras
│   └── model_e7.keras
├── results/
│   ├── experiment_results.csv
│   ├── test_classification_report.txt
│   ├── test_confusion_matrix.csv
│   └── training_histories.json
└── samples/
    ├── 00441.ppm
    ├── 01685.ppm
    ├── 05277.ppm
    ├── 06612.ppm
    ├── 09839.ppm
    └── 10841.ppm
```

| File | Purpose |
| --- | --- |
| [notebook.ipynb](notebook.ipynb) | Final executed notebook |
| [app.py](app.py) | Streamlit application |
| [presentation.pptx](presentation.pptx) | Final project presentation |
| [requirements.txt](requirements.txt) | Python dependencies |
| [class_names.json](class_names.json) | 43 class labels |
| [preprocessing_config.json](preprocessing_config.json) | E8 preprocessing settings and test metrics |
| [best_model.keras](models/best_model.keras) | Selected E8 model |
| [model_e7.keras](models/model_e7.keras) | Alternative fine-tuned E7 model |
| [experiment_results.csv](results/experiment_results.csv) | Validation results for nine experiments |
| [test_classification_report.txt](results/test_classification_report.txt) | Per-class E8 test metrics |
| [test_confusion_matrix.csv](results/test_confusion_matrix.csv) | E8 test confusion matrix |
| [training_histories.json](results/training_histories.json) | Training histories for the app |
| [samples/](samples/) | Six demo images: [00441.ppm](samples/00441.ppm), [01685.ppm](samples/01685.ppm), [05277.ppm](samples/05277.ppm), [06612.ppm](samples/06612.ppm), [09839.ppm](samples/09839.ppm), [10841.ppm](samples/10841.ppm) |

</details>

## Acknowledgments

I completed this project as part of the Epsilon AI Deep Learning program.

Main Epsilon AI GitHub account: [https://github.com/epsilonai](https://github.com/epsilonai)

## Author

**Ibrahim Mohamed Mahrous**

Walkthrough video link will be added once available.
