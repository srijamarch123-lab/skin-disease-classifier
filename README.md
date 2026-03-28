# Skin Disease Classifier 

A deep learning model that classifies skin lesions into 7 disease categories using Transfer Learning on the HAM10000 dataset.

##  What it does
Upload a skin lesion image → model predicts the disease with confidence scores

## 🏷️ Disease Categories
- `nv` — Melanocytic nevi (moles)
- `mel` — Melanoma
- `bkl` — Benign keratosis
- `bcc` — Basal cell carcinoma
- `akiec` — Actinic keratoses
- `vasc` — Vascular lesions
- `df` — Dermatofibroma

##  Tech Stack
- Python 3.10
- PyTorch & TorchVision
- Transfer Learning (ResNet50 pretrained on ImageNet)
- HAM10000 Dataset (10,000 dermoscopy images)

## Project Structure
```
skin-disease-classifier/
├── dataset.py       # Custom PyTorch Dataset class
├── model.py         # ResNet50 transfer learning model
├── train.py         # Training loop
├── predict.py       # Run predictions on new images
└── data/            # HAM10000 dataset (not pushed to GitHub)
```

##  Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/skin-disease-classifier.git
cd skin-disease-classifier
```

### 2. Create virtual environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download dataset
```bash
kaggle datasets download -d kmader/skin-cancer-mnist-ham10000
Expand-Archive skin-cancer-mnist-ham10000.zip -DestinationPath data
```

### 5. Train the model
```bash
python train.py
```

### 6. Predict on an image
```bash
python predict.py data/HAM10000_images_part_1/ISIC_0024306.jpg
```

##  Results
- Training Loss: 0.8532 → 0.5668 over 10 epochs
- Model: ResNet50 with frozen backbone, fine-tuned final layer
- Dataset: 10,015 images across 7 classes

##  Author
Srija Ghoshdastidar