# Breast Cancer Diagnosis Support System (BCDS)
<p align="center">
<img src="https://img.shields.io/badge/Python-3.8%2B-blue"/>
<img src="https://img.shields.io/badge/Framework-Flask-green"/>
<img src="https://img.shields.io/badge/AI-ResNet50%20%7C%20Llama--3.2-orange"/>
<img src="https://img.shields.io/badge/Field-Medical%20Imaging-red"/>
<img src="https://img.shields.io/badge/License-MIT-lightgrey"/>
</p>

<p align="center">
<h1>Breast Cancer Detection from Histopathological Images using Deep Learning</h1>
</p>

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Project Structure](#-project-structure)
- [Directory Structure](#-directory-structure)
- [System Configuration](#-system-configuration)
- [Installation & Usage](#-installation--usage)
- [Updates & Notes](#-updates--notes)

---

## Overview

This project presents a comprehensive **Breast Cancer Diagnosis Support System (BCDS)** designed for analyzing histopathological images using Deep Learning.

The system enables users to upload medical images (JPG, PNG, DICOM) and predicts tumor characteristics:

- **Benign (Non-cancerous)**
- **Malignant (Cancerous)**

The prediction model is built upon an optimized **ResNet50 architecture**, ensuring high accuracy and reliability.

Additionally, the system integrates an AI-powered chatbot based on **Llama-3.2**, which assists users by:

- Explaining diagnostic results  
- Translating medical terminology  
- Providing recommended next steps  

---

## Project Structure

The source code is organized into modular components for scalability and maintainability:
```
BREAKHIS_WEBSITE/
├── static/ # Static resources
│ └── uploads/ # Temporary uploaded images
├── templates/ # Frontend UI (HTML)
│ ├── Trang_Chu.html # Upload interface
│ └── Trang_KQ.html # Result + Chatbot interface
├── app.py # Flask backend (API + AI integration)
├── model.keras # Pre-trained Deep Learning model
├── venv/ # Virtual environment
└── README.md # Project documentation
```
---

## Directory Structure

After processing, uploaded images are handled temporarily and removed automatically:
```
static/uploads/
```

### 1.1 Processing Flow

| Step | Description |
|------|------------|
| Upload | User uploads image (JPG, PNG, DICOM) |
| Preprocessing | Resize & normalize to 224x224 using ResNet50 standard |
| Prediction | Model outputs probability score |
| Classification | Threshold = 0.5 (Benign / Malignant) |
| Cleanup | Uploaded file is deleted for privacy |

---

## System Configuration

System behavior and logic are primarily defined in:
```
app.py
```

### Key Configurations:

- **Input Size**: 224 × 224 (ResNet50 standard)  
- **Threshold**: 0.5  
- **Supported Formats**: JPG, PNG, DICOM  

### AI Chatbot Configuration:

- **Model**: `meta-llama/Llama-3.2-3B-Instruct`  
- **API**: Hugging Face  
- **Environment Variable**:
  - `HF_TOKEN`

---

## Installation & Usage

### 2.1 System Requirements

- Python 3.8 or higher  
- Required Libraries:
  - flask  
  - tensorflow  
  - pillow  
  - numpy  
  - requests  

---

### 2.2 Installation
```
pip install flask tensorflow pillow requests numpy
```

---

### 2.3 Execution

1. Initialize virtual environment:
```
python -m venv venv
venv\Scripts\activate # Windows
source venv/bin/activate # Linux/Mac
```

2. Configure Hugging Face API:
```
set HF_TOKEN=your_token_here # Windows
export HF_TOKEN=your_token_here # Linux/Mac
```

3. Run application:
```
python app.py
```

Access the system at:
```
http://127.0.0.1:5000
```

---

## Updates & Notes

### 4.1 Model Description

The system utilizes a Deep Learning model based on **ResNet50**, fine-tuned for histopathological image classification.

- Output: Probability score (0 → 1)  
- Decision Boundary:  
  - < 0.5 → Benign  
  - ≥ 0.5 → Malignant  

---

### 4.2 AI Assistant Behavior

The chatbot is designed with a medical-support orientation:

- Simplifies complex medical terms  
- Provides bilingual explanations (Vietnamese / English)  
- Enforces strict **medical disclaimers** for safety  

---

### 4.3 Security & Privacy

- Uploaded images are **not stored permanently**  
- Automatic deletion after processing  
- Ensures confidentiality of medical data  

---

### Sample Output
```
---------------------- DIAGNOSIS RESULT ----------------------
🔹 Prediction: Malignant
🔹 Probability: 0.8732
🔹 Confidence Level: High

🧠 AI Assistant:
"This result indicates a high likelihood of malignant tumor.
Please consult a medical professional for further diagnosis."
```

---

## ⚠️ Important Disclaimer

This system is developed for **educational and research purposes only**.

- AI predictions are **not a substitute for professional diagnosis**
- Users must consult:
  - Doctors  
  - Medical laboratories  

---
## 📥 Download Model

Due to GitHub file size limitations, the trained model is not included in this repository.

Please download it here:
```
https://drive.google.com/file/d/1ZRyS3-y4aCUQSpld5X6iYHdIYKodE-hh/view?usp=sharing
```
---

## Contact

- Author: Bach Ngoc Vy  
- Project: Breast Cancer Diagnosis Support System (BCDS)
