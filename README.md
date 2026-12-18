# Brain-Tumor-Classification
Brain Tumor Classification is a deep learning project that classifies brain MRI scans into four categories: **Glioma**, **Meningioma**, **Pituitary Tumor**, and **No Tumor**. The project uses transfer learning with a pretrained **EfficientNetB0** model to help automate and speed up the early screening of brain tumors from MRI images.


<!-- Add your demo video / screenshot link here -->


## 1. Overview

---

This project outlines the development of an image classification model for brain tumor detection using MRI scans. The model:

- Takes a brain MRI image as input and predicts whether a tumor is present.

- Identifies the type of tumor (Glioma, Meningioma, or Pituitary) in the event a tumor is detected.

## 2. Motivation

---

Brain tumors are among the most serious medical conditions, and early, accurate diagnosis is critical for treatment planning. Manually reviewing MRI scans is time-consuming and depends heavily on expert radiologists. A deep learning model that can automatically classify MRI scans can assist doctors by providing a fast second opinion, reducing workload, and supporting earlier detection.

## 3. Success Metrics

---

The success of the project will be measured based on the following metrics:

- Overall accuracy of the model on unseen test data.
- Precision, recall, and F1 score for each tumor class.
- High recall for tumor classes, so that tumors are not missed.

## 4. Requirements & Constraints

---

### 4.1 Functional Requirements

The model should provide the following functionality:

- Users can provide a brain MRI image and receive a prediction of the tumor class.
- Users can view the performance metrics of the model (classification report and confusion matrix).
- Users can visualize the dataset and the training progress of the model.

### 4.2 Non-functional Requirements

- The model should have high accuracy, precision, recall, and F1 score.
- The model should generalize well to unseen MRI images.
- The training pipeline should be reproducible and easy to run.

### 4.3 Constraints

- The project is built using TensorFlow/Keras.
- Training was performed on CPU (TensorFlow GPU support is not available on native Windows), so a lightweight model (EfficientNetB0) was chosen.

### 4.4 Out-of-scope

- Tumor segmentation (locating the exact tumor region in the image).
- Clinical deployment or use as a replacement for medical diagnosis.

## 5. Methodology

---

### 5.1. Problem Statement

The problem is to develop a deep learning model that classifies brain MRI images into one of four classes: glioma, meningioma, pituitary tumor, or no tumor.

### 5.2. Data

The dataset consists of **7,200 brain MRI images** split into training and testing sets:

| Class       | Training | Testing |
|-------------|----------|---------|
| Glioma      | 1,400    | 400     |
| Meningioma  | 1,400    | 400     |
| No Tumor    | 1,400    | 400     |
| Pituitary   | 1,400    | 400     |
| **Total**   | **5,600**| **1,600**|

The dataset is perfectly balanced across all four classes. All images are resized to **224 × 224 × 3** before being passed to the model.

### 5.3. Techniques

The following deep learning techniques are used:

- Data loading with `tf.data` pipelines
- Train / validation split to keep the test set unseen
- Optional data augmentation (random flip, rotation, zoom, and contrast)
- Transfer learning using EfficientNetB0 pretrained on ImageNet
- Two-stage training: feature extraction followed by fine-tuning
- Model evaluation using classification report and confusion matrix

## 6. Model Architecture

---

```
Input (224 x 224 x 3)
        │
EfficientNetB0 (pretrained on ImageNet, include_top=False)
        │
GlobalAveragePooling2D
        │
Dropout (0.3)
        │
Dense (4, Softmax)  →  glioma | meningioma | notumor | pituitary
```

- **Total parameters:** ~4.05 million
- **Optimizer:** Adam
- **Loss function:** Categorical Cross-Entropy

## 7. Pipeline

---

The project follows an end-to-end deep learning workflow, from raw MRI images to predictions on new scans.

The pipeline follows the following sequence of steps:

`Data`: The pipeline starts with the MRI images organized into `Training` and `Testing` folders, with one sub-folder per class.

`Preprocessing`: Images are loaded using `image_dataset_from_directory`, resized to 224 × 224, batched (batch size 32), and labels are one-hot encoded.

`Train / Validation Split`: 20% of the training images are held out as a validation set to monitor training, so the test set stays unseen until the final evaluation.

`Data Augmentation (optional)`: Random horizontal flips, rotations, zooms, and contrast changes can be applied to the training images (`--augment`) to increase variety and reduce overfitting.

`Feature Extraction (Stage 1)`: The EfficientNetB0 base is frozen and only the new classification head is trained, so the model learns to map pretrained image features to the four tumor classes.

`Fine-Tuning (Stage 2)`: The last 20 layers of EfficientNetB0 are unfrozen (BatchNormalization layers stay frozen) and retrained with a very small learning rate (1e-5), allowing the model to adapt its high-level features to MRI images without losing what it already learned. Early stopping restores the best weights based on validation loss.

`Model Evaluation`: The trained model is evaluated on the 1,600 unseen test images using precision, recall, F1 score, and a confusion matrix.

`Model Saving`: The final model is saved (`brain_tumor_efficientnetb0_finetuned.keras`) so it can be reused without retraining.

`Prediction`: The saved model is loaded to predict the tumor class of new MRI images.

## 8. Results

---

| Stage                           | Test Accuracy |
|---------------------------------|---------------|
| Stage 1 – Feature Extraction    | ~87%          |
| Stage 2 – Fine-Tuning           | **~89%**      |

**Classification report on the test set (1,600 images):**

| Class       | Precision | Recall | F1-Score |
|-------------|-----------|--------|----------|
| Glioma      | 0.94      | 0.72   | 0.81     |
| Meningioma  | 0.81      | 0.88   | 0.85     |
| No Tumor    | 0.89      | 0.99   | 0.94     |
| Pituitary   | 0.95      | 0.98   | 0.97     |
| **Macro Avg** | **0.90** | **0.89** | **0.89** |

- The model detects **99%** of the scans with no tumor and **98%** of pituitary tumors.
- These results come from the original experiment in the notebook (trained without augmentation). Re-running the script may give slightly different numbers because it holds out 20% of the training data for validation.
- Glioma has the lowest recall (72%), because some glioma scans are confused with meningioma. This is the main area for future improvement.

## 9. Limitations

---

The 89% test accuracy only holds for MRI images that look like the training data. When the model was tested with brain MRI images from other sources (radiology websites), it failed on high-grade gliomas:

| Test image (from the internet) | True class | Model prediction | Glioma probability |
|-------------------------------|------------|------------------|--------------------|
| High-grade glioma, axial T1   | Glioma     | No tumor (87%)   | 0.1%               |
| Glioblastoma, axial T1 contrast-enhanced | Glioma | Meningioma (66%) | 0.9%           |
| Glioblastoma with a colored highlight | Glioma | No tumor (80%) | 0.4%               |

### Why this happens: dataset bias (shortcut learning)

Investigating the training data showed that each class in this Kaggle dataset comes mostly from a different source, so the classes differ in ways unrelated to the tumor itself:

| Class      | Typical training images | Average brightness (0–255) |
|------------|-------------------------|----------------------------|
| Glioma     | Dark, contrast-enhanced scans, mostly side (sagittal) and front (coronal) views, with faint, poorly defined tumors | 33 |
| Meningioma | Bright, clearly outlined round masses | 44 |
| Pituitary  | Mixed | 49 |
| No tumor   | Bright, top-down (axial) slices from various scan types | 59 |

As a result, the model partly learned shortcuts instead of tumor features:

- A **bright, top-down slice** looks like a typical "no tumor" image, so a subtle glioma on such a slice is predicted as **no tumor**.
- A **bright, clearly outlined mass** looks like a typical "meningioma", so a ring-enhancing **glioblastoma** is predicted as **meningioma**.

Converting the images to grayscale or matching their brightness to the training data did not fix the predictions (the glioma probability stayed below 2%). This confirms that the problem is missing variety in the training data, not the preprocessing.

The test set has the same bias as the training set, so the 89% accuracy does not reveal this problem. It only became visible when the model was tested on real-world images.

### Other limitations

- Trained on a single public dataset of 2D MRI slices; it has not been validated on clinical data.
- It always predicts one of the four classes, even for other conditions (e.g., brain metastases) or for images that are not brain MRI scans.
- Images with annotations, colored overlays, or heavy compression (e.g., internet thumbnails) are outside the training distribution.

## Technologies Used
- **Python:** Core programming language for the project.
- **TensorFlow / Keras:** Used to build, train, and fine-tune the deep learning model.
- **EfficientNetB0:** Pretrained CNN used as the backbone for transfer learning.
- **NumPy & Pandas:** Used for data handling and processing.
- **Scikit-learn:** Used for the classification report and confusion matrix.
- **Matplotlib & Seaborn:** Used for data visualization and plotting results.
- **Jupyter Notebook:** Used for experimentation and model development.
- **Streamlit:** Provides an interactive web app where users can upload an MRI image and get an instant prediction.

## Installation
To run Brain Tumor Classification locally, follow these steps:

1. Clone the repository:
```
git clone https://github.com/Gauthamgauth/Brain-Tumour-Classification.git
cd Brain-Tumour-Classification
```

2. Set up a virtual environment:
```
conda create -n venv python==3.10 -y
conda activate venv
```

3. Install the required dependencies:
```
pip install -r requirements.txt
```

4. Download the dataset:
Download the brain MRI dataset and place it in the project root with the following structure:
```
data/
├── Training/
│   ├── glioma/
│   ├── meningioma/
│   ├── notumor/
│   └── pituitary/
└── Testing/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/
```

5. Train and evaluate the model:
```
python Brain_Tumor_Classification.py train
```
Optional flags: `--epochs-head 10`, `--epochs-fine 10`, `--augment` (turn on data augmentation).

6. Predict the tumor class of a new MRI image:
```
python Brain_Tumor_Classification.py predict path/to/mri_image.jpg
```

7. Launch the Streamlit demo app:
```
streamlit run app.py
```
Open http://localhost:8501, then drag and drop an MRI image (or pick one of the sample images) to get the predicted tumor class with the probability for each class.

Or explore the full experiment step by step in the notebook:
```
jupyter notebook Brain_Tumor_Classification.ipynb
```

## Usage
1. Run the `train` command. 20% of the training images are held out for validation, and the test set is used only once for the final evaluation.
2. The script prints the classification report and saves plots to the `results/` folder (class distribution, training history, confusion matrix, per-class performance, sample predictions).
3. The best model is saved as `brain_tumor_efficientnetb0_finetuned.keras`.
4. Run the `predict` command with any MRI image to get the predicted tumor class and the probability for each class.

## Sample Predictions
- An MRI scan showing a glioma → **Predicted: glioma**
- An MRI scan showing a pituitary tumor → **Predicted: pituitary**
- An MRI scan of a healthy brain → **Predicted: notumor**

## Future Improvements
- Fix the dataset bias by adding more varied glioma data, such as axial contrast-enhanced slices from the BraTS dataset (high-grade gliomas and glioblastomas). Include tumor-free slices from the same scans in the "no tumor" class, so the model cannot learn a new source-based shortcut.
- Evaluate on an external test set from a different source, not only on the Kaggle test split.
- Improve glioma recall using class weights, more augmentation, or a larger model (EfficientNetB3 / ResNet50).
- Add Grad-CAM visualizations to show which regions of the MRI the model focuses on, to check whether it looks at the tumor or at shortcuts such as brightness and scan view.
- Deploy the Streamlit app with Docker for a reproducible environment.

## Contributing
We welcome contributions from the community! If you'd like to contribute, please follow these steps:

1. Fork the repository.
2. Create a new branch (git checkout -b feature-branch).
3. Make your changes.
4. Commit your changes (git commit -m 'Add new feature').
5. Push to the branch (git push origin feature-branch).
6. Create a new Pull Request.

## License
This project is licensed under the MIT License. See the LICENSE file for more details.

## Disclaimer
This project is for educational and research purposes only and is not intended for clinical diagnosis.
