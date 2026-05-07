# 🧠 Face Recognition & Anti-Spoofing System

**English** · [Türkçe](README.tr.md)

This project provides a real-time face recognition system with optional anti-spoofing detection. It includes a user interface built with `customtkinter`, and supports both live webcam input and pre-trained models for accurate recognition and liveness verification.

> ✅ **Tested on:** Python **3.10.13**

---

## ⚙️ Installation

To set up this project locally, follow the steps below.

###  Clone the Repository

```bash
git clone https://github.com/feyzanuraydinn/face-recognition-anti-spoofing.git
cd face-recognition-anti-spoofing
```

### 📦 Required Dependencies

Install the required packages using pip:

```bash
pip install -r requirements.txt
```

> If you plan to use GPU acceleration To speed up training, it is recommended to install TensorFlow with GPU support, please follow the 
[official guide](https://www.tensorflow.org/install/pip#linux) to install CUDA/cuDNN.

---

## 📥 Download Required Models & Datasets

### 🧠 VGG-Face Pre-trained Weights

Download the VGG-Face weights file and place it in the correct directory:

```bash
# Create the directory structure
mkdir -p models/pre_trained_models

# Download VGG-Face weights (choose one of the following options):
```

**Option 1: Kaggle (Recommended)**
- 📎 [VGG Face Weights on Kaggle](https://www.kaggle.com/datasets/vincentscheltjens/vgg-face-weightsh5)
- Download `vgg_face_weights.h5` and place it in `models/pre_trained_models/`

**Option 2: Hugging Face**
- 📎 [VGG Face Weights on Hugging Face](https://huggingface.co/RaphaelLiu/EvalCrafter-Models/blob/main/vgg_face_weights.h5)
- Download `vgg_face_weights.h5` and place it in `models/pre_trained_models/`

**Option 3: GitHub**
- 📎 [VGG Face Weights on GitHub](https://github.com/yzhang559/vgg-face/blob/master/vggface.h5)

### 📊 Dataset Options

Choose one of the following datasets or collect your own data:

**Option 1: Project Dataset (Recommended - Ready to Use)**
- 📎 [Project Face Recognition Dataset - Google Drive](https://drive.google.com/file/d/1cPuukTOAoHfNtMm4s8ZoIiA8QOyVyWzo/view?usp=drive_link)
- ✅ **Pre-processed and optimized** for this specific project
- ✅ **Proper folder structure** already implemented
- ✅ **224x224 resolution** images ready for VGG-Face
- 🎯 **Perfect for testing** the system immediately
- 🔧 **Expandable**: You can add your own face data to this dataset
- 📁 Contains multiple celebrity classes with sufficient training samples

**Option 2: Celebrity Face Recognition Dataset (Large)**
- 📎 [Celebrity Dataset - 800k+ images, 1100+ celebrities](https://github.com/prateekmehta59/Celebrity-Face-Recognition-Dataset)
- Contains ~700-800 images per celebrity class
- Pre-scraped from Google with no duplicates

**Option 3: CelebA Dataset (Research Standard)**
- 📎 [CelebA Official Website](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html)
- 📎 [CelebA on Kaggle](https://www.kaggle.com/datasets/jessicali9530/celeba-dataset)
- 200K+ celebrity images with 40 attribute annotations

**Option 4: Small Celebrity Dataset (Quick Start)**
- 📎 [Celebrity Face Dataset - Kaggle](https://www.kaggle.com/datasets/vishesh1412/celebrity-face-image-dataset)
- 1800+ images of 18 celebrities
- Good for testing and quick prototyping

### 📁 Dataset Structure

**⚠️ IMPORTANT:** The `dataset/` folder must be placed in the **project root directory** (same level as your main scripts).

For best results, organize your dataset following this exact structure (same as the provided project dataset):

```
face-recognition-anti-spoofing/          # Project root directory
├── dataset/                             # ← Dataset folder in root directory
│   ├── train/
│   │   ├── Person1/
│   │   │   ├── image1.jpg
│   │   │   ├── image2.jpg
│   │   │   ├── image3.jpg
│   │   │   └── ... (recommended: 400-500 images per person)
│   │   ├── Person2/
│   │   │   ├── image1.jpg
│   │   │   ├── image2.jpg
│   │   │   └── ...
│   │   └── ...
│   └── val/
│       ├── Person1/
│       │   ├── val_image1.jpg
│       │   └── ... (recommended: 50-100 images per person)
│       ├── Person2/
│       │   └── ...
│       └── ...
├── models/
├── collect_data/
├── app.py
├── requirements.txt
└── ... (other project files)
```

### 🔧 Expanding the Project Dataset

If you want to use the project dataset as a base and add your own faces:

1. **Download the project dataset** from the Google Drive link above
2. **Extract it to your project root directory** (the `dataset/` folder should be at the same level as `app.py`)
3. **Add your own person folder** in both `train/` and `val/` directories:
   ```bash
   dataset/train/YourName/
   dataset/val/YourName/
   ```
4. **Collect your face images** using the webcam script: `collect_data/collect_data_cam.py`
5. **Preprocess your images** to 224x224 resolution using the provided scripts
6. **Retrain the model** to include your new class

### 💡 Tips for Custom Dataset Creation

- **Image Quality**: Use high-resolution, well-lit face images
- **Variety**: Include different angles, expressions, and lighting conditions
- **Consistency**: All images should be 224x224 pixels for VGG-Face compatibility
- **Balance**: Try to have similar number of images per person (400-500 for training)
- **Validation Split**: Keep 10-20% of images in the `val/` folder for testing
- **Location**: Ensure the `dataset/` folder is in the project root directory

---

## 📦 1. Dataset Preparation

To build and train the facial recognition model, you first need a well-structured dataset of labeled face images. The dataset can be collected through two main approaches:

> **📍 Important:** Make sure your `dataset/` folder is located in the project root directory before proceeding with data collection or training.

---

### 1.1 🌐 Web Scraping

Located under `collect_data/web_scrapping/`, these scripts allow automated collection of face images from the internet using various search engines.

#### Scripts:

---

#### `bing_download.py`

```python
from bing_image_downloader import downloader

class_file_path = 'files/classes.txt'

lst = []
with open(class_file_path, 'r') as file:
    for line in file:
        _, name = line.strip().split(': ')
        lst.append(name)

for rep in lst:
    downloader.download(rep, limit=5, output_dir='bing_images',
                        adult_filter_off=True, force_replace=False, timeout=60)
```

> Requires: `pip install bing-image-downloader`

---

#### `celebrity_images_download.py`

```python

# Downloads celebrity face images using various keyword combinations
search_keyword = ['Tom Hanks']
keywords = [' face', ' side face', ' looking up', ' looking down', 
            ' wearning glasses', ' happy face', ' nose', ' close up']
```

> Downloads multiple variations of a name + descriptor.  
> Output is saved in folders named after each celebrity.

---

#### `duckduckgo_download.py`

```python
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

# Uses DuckDuckGo image search and collects image URLs using Selenium
# Saves images for a list of queries
```

> Requires: `pip install selenium webdriver-manager requests`

---

#### `simple_download.py`

```python
from simple_image_download import simple_image_download as simp

response = simp.simple_image_download
lst = ["Nick Offerman", "Leonardo Dicaprio"]

for rep in lst:
    response().download(rep, 300)
```

> Requires: `pip install simple_image_download`

---

#### `google_download.py`

```python
from google_images_download import google_images_download

def download_images(query, limit, output_directory):
    response = google_images_download.googleimagesdownload()
    arguments = {
        "keywords": query,
        "limit": limit,
        "print_urls": True,
        "output_directory": output_directory
    }
    response.download(arguments)

# Example:
download_images("Brad Pitt", 100, "downloads")
```

> ⚠ May be outdated due to Google Image Search changes.

---

### 1.2 📷 Collecting from Webcam

Script: `collect_data/collect_data_cam.py`

This script captures images using the local webcam:

- Saves images into structured folders, e.g. `dataset/train/PersonName/`
- Useful for collecting your own face data in real time.
- Automatically captures multiple samples per person.

> **Note:** This script automatically saves to the correct `dataset/` folder structure in your project root.

---

### 1.3 ✂️ Preprocessing & Resizing

Collected images need to be cropped and resized for consistency and compatibility with the facial recognition model.

#### Scripts:

- `crop_and_resize.py` — Detects, crops, and resizes face images.
- `crop_and_resize_delete_broken.py` — Same as above, but also deletes broken or unreadable files.
- `resize.py` — Uniformly resizes all images to a specific resolution (typically 224x224).

> All images should be resized to **224x224** to match the input shape of the VGG-Face model.

---
## 🧠 2. Model Training

Once your dataset is ready and preprocessed in the project root directory, you can proceed with training the face recognition classifier. This step involves:

- Loading the **VGG-Face** pre-trained model
- Extracting feature vectors from images
- Training a custom classifier on these embeddings
- Saving both the trained model and class labels

### 📥 2.1 VGG-Face Model Loading

The script uses a custom `get_vgg_face_model()` function to build and load a VGG-Face network with pre-trained weights from:

```
models/pre_trained_models/vgg_face_weights.h5
```

This model is used as a feature extractor, and the last softmax layer is removed so the output is a 2622-dimensional embedding vector.

### 🧹 2.2 Dataset & Label Preparation

Before training begins, the script:

1. Reads all person folders inside `dataset/train/` (from the project root)
2. Creates a `classes.txt` file in `files/classes.txt` format:
    ```
    0: Adele
    1: Amy Acker
    ...
    ```

This allows consistent mapping between class names and indices.

### ✏️ 2.3 Feature Extraction

For each image inside the `train/` and `val/` folders, the script:

- Loads the image and resizes it to **224x224**
- Converts it to a NumPy array
- Preprocesses it using VGG's normalization
- Passes it through the VGG model to get a feature vector

These feature vectors are used to train the final classifier.

### 🧠 2.4 Custom Classifier

A custom fully connected neural network is defined using `tensorflow.keras.Sequential`. It consists of:

- Dense layers with `tanh` activation and dropout
- Final dense layer with `softmax` to predict one of the person classes

```python
classifier_model = Sequential()
classifier_model.add(Dense(100, input_dim=..., activation='tanh'))
classifier_model.add(Dropout(0.3))
classifier_model.add(Dense(10, activation='tanh'))
classifier_model.add(Dropout(0.2))
classifier_model.add(Dense(num_classes, activation='softmax'))
```

> 🔎 **Note:** This architecture was inspired by the paper  
> [**Face Images Classification using VGG CNN**](https://www.academia.edu/65297166/Face_Images_Classification_using_VGG_CNN)  
> The authors describe a simple yet efficient fully-connected classifier built on top of VGG embeddings.  
> You can review the paper for a deeper understanding of the network structure and experimental results.

### 🏃 2.5 Model Training & Saving

The model is compiled with:

- Loss: `sparse_categorical_crossentropy`
- Optimizer: `Nadam`
- Metric: `accuracy`

It is trained on the extracted embeddings:

```python
classifier_model.fit(x_train, y_train, epochs=100, validation_data=(x_test, y_test))
```

After training, the model is saved to:

```
models/my_trained_models/my_model.h5
```

> ⚠️ Make sure the folder `models/my_trained_models/` exists before running this script.

---
## 🧪 3. Model Testing & Integration

This project offers **two main testing options**: (1) traditional login-based face verification with anti-spoofing, and (2) real-time camera feed recognition with or without spoof detection.

---

### 📌 3.1 Face Recognition Model

The `FaceRecognition` class handles real-time recognition using a pre-trained VGG-Face model and a custom classification layer.

It:
- Loads VGG-Face model weights.
- Detects faces with `cvzone.FaceDetectionModule`.
- Extracts face embeddings and predicts identities.
- Uses `K.eval(...)` to obtain encoded vectors from the VGG model.

---

### 🛡️ 3.2 Anti-Spoofing Model

We integrated the [InsightFace anti-spoofing project](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing) into our workflow.

Anti-spoofing is highly sensitive to:
- **Lighting**
- **Camera quality**
- **Framing and resolution**

We recommend thorough testing in various conditions.

📂 Our implementation wraps the official model logic inside:
- `AntiSpoofPredict`
- `generate_patches.py`
- `utility.py`

### 🔍 Real vs. Spoof Labels

- `label == 1 and score > 0.8` → Real
- Anything else → Spoofed

For further understanding, consult the original repo:
> https://github.com/minivision-ai/Silent-Face-Anti-Spoofing

---

### 📱 3.3 Testing via Mobile Camera

Instead of using the default webcam, we used the **Camo Studio** tool to test the system with a smartphone camera.

> 🔗 [Camo Studio by Reincubate](https://reincubate.com/camo/)

This provided:
- Better quality images
- More realistic spoof testing

---

### 🧪 3.4 Testing Options

| Mode | Script | Anti-Spoofing | GUI |
|------|--------|----------------|-----|
| **Login** | `app.py` | ✅ Yes (Toggle) | ✅ Yes |
| **Live Cam Feed** | `app_cam_feed.py` | ✅ Yes (Toggle) | ✅ Yes |

Both applications include an **Anti-Spoofing toggle switch** in the UI that allows you to enable or disable liveness detection in real-time.

---

### 🖥️ 3.5 Interface

The `app.py` script provides a sleek GUI using [`customtkinter`](https://github.com/TomSchimansky/CustomTkinter). If you'd like to build your own interface:

> ✅ Check: https://github.com/TomSchimansky/CustomTkinter

Features include:
- Modern dark-themed interface
- Live video preview with centered layout
- Login button with visual feedback
- **Anti-Spoofing toggle switch** for real-time liveness detection control
- Colored recognition and spoofing feedback (green for success, red for failure)
- Sound effects via `pygame` for login feedback

---

## 🚀 Running the Application

After completing the installation and training steps above, run one of the following:

```bash
# Login-based face verification with anti-spoofing
python app.py

# Real-time camera feed recognition
python app_cam_feed.py
```

---

## 📚 Additional Resources

- [VGG-Face Paper](https://www.robots.ox.ac.uk/~vgg/publications/2015/Parkhi15/parkhi15.pdf)
- [Silent Face Anti-Spoofing](https://github.com/minivision-ai/Silent-Face-Anti-Spoofing)
- [DeepFace Library Documentation](https://github.com/serengil/deepface)
- [CustomTkinter Documentation](https://github.com/TomSchimansky/CustomTkinter)

---

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
