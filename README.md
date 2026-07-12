# 🌿 Plant Leaf Disease Classifier & Reproduction Pipeline

A high-performance dual-model deep learning pipeline for identifying diseases in **Tomato**, **Potato**, and **Capsicum (Pepper)** leaves, complete with a premium **Streamlit web application** for interactive diagnosis.

This repository implements the end-to-end pipeline (data preprocessing, split, training, evaluation, and inference) using both a **fine-tuned ResNet-18** (★ Primary model) and a **custom 4-block CNN** (Secondary model) on the public **PlantVillage** benchmark dataset.

---

## 🚀 Key Features

* **Unified Train/Val/Test Split (80/10/10)**: Shared identically by both models for strict apples-to-apples performance comparisons.
* **Auto-Environment Detection**: Automatic CPU/GPU configuration. Runs a fast-training mode on CPU runtimes by downsampling the dataset to avoid timeouts.
* **Zero-Setup Data Fetching**: Utilizes `kagglehub` to download and structure the dataset in Google Colab with no API keys or manual uploads.
* **Streamlit Web Application**: Responsive user interface for uploading leaf photos and displaying classifications, confidence graphs, and recommendations.
* **Zero-Fastai Web App Deployment**: The Streamlit interface runs completely on standard PyTorch and Torchvision, allowing fast page load times and no pickle serialization bugs.

---

## 🛠️ Installation & Setup

To run the Streamlit app locally, clone the repository and install the dependencies:

```bash
# Clone the repository
git clone <your-repository-url>
cd <your-repository-name>

# Install the required packages
pip install -r requirements.txt
```

---

## 📈 Model Performance & Comparison

Metrics evaluated on the identical held-out 10% test set:

| Model Architecture | Accuracy | Macro F1-score | Use Case |
| :--- | :---: | :---: | :---: |
| **ResNet-18 (★ Primary)** | **~98%+** | **~98%+** | **Production & Slide Metrics** |
| **Custom CNN (Secondary)** | ~88% - 92% | ~88% - 91% | Internal Baseline comparison |

---

## 💻 Workflow

### Part 1: Training the Models (Google Colab / Kaggle)

1. Upload **`reproduce_pipeline.ipynb`** to [Google Colab](https://colab.research.google.com/).
2. Change the runtime type to **T4 GPU** (*Runtime* -> *Change runtime type* -> *T4 GPU*).
3. Uncomment the first code block to install the libraries:
   ```python
   !pip install -U fastai torch torchvision kagglehub torchinfo
   ```
4. Run all cells. The notebook will automatically download the PlantVillage dataset via `kagglehub`, filter target crops, train both models, and save the weights under the `models/` directory.

### Part 2: Running the Web App Locally

1. Download the generated training outputs from Google Colab and place them in the `models/` directory of this workspace:
   * `resnet18_best.pth`
   * `custom_cnn_best.pth`
   * `class_indices.json`
2. Start the local Streamlit application:
   ```bash
   streamlit run app.py
   ```
3. Upload a leaf image from the test suite to run predictions.

---

## 📁 Repository Structure

```text
├── app.py                  # Streamlit Web UI Application
├── reproduce_pipeline.ipynb # End-to-end training and evaluation notebook
├── requirements.txt         # Project package dependencies
├── .gitignore              # Git ignore rules
└── models/                 # Model weights directory (to be created after training)
    ├── custom_cnn_best.pth
    ├── resnet18_best.pth
    └── class_indices.json
```

---

## 🤝 Credits & References

Special thanks to the developers and repositories below whose architectures, codebases, and tutorials served as valuable references during the design and replication of this pipeline:

* **[the_plant_doctor](https://github.com/Denisganga/the_plant_doctor)** by [Denis Ganga](https://github.com/Denisganga) — Reference implementation for ResNet fine-tuning.
* **[plant-disease-classifier-pytorch-custom-cnn](https://www.kaggle.com/code/sayedgamal99/plant-disease-classifier-pytorch-custom-cnn)** by [Sayed Gamal](https://www.kaggle.com/sayedgamal99) — Reference notebook for Custom PyTorch CNN architectures.
* **[Plant-Disease-Prediction-using-CNN](https://github.com/SiddharthDhirde/Plant-Disease-Prediction-using-CNN)** by [Siddharth Dhirde](https://github.com/SiddharthDhirde) — Reference pattern for Streamlit application setup.
