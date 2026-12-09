# Handwritten Digit Recognizer

**Author**: Sarthak | IIT Patna  
**Objective**: Learning about MLPs and CNN Models  
**Live Demo**: [https://handwritten-digit-recognizer-yspb.onrender.com/](https://handwritten-digit-recognizer-yspb.onrender.com/)

## Overview

This repository presents a handwritten digit recognition web app powered by a custom CNN trained on the MNIST dataset and served with **FastAPI**, **ONNX Runtime**, and a responsive **HTML5 Canvas** frontend.
The model predicts handwritten digits from **0 to 9** with an accuracy of ***99.5%***.

## Table of Contents

- [Project Structure](#project-structure)
- [Build Requirements](#build-requirements)
- [Environment Building](#environment-building)
- [Model Building & ONNX Export](#model-building--onnx-export)
- [Model Evaluation](#model-evaluation)
- [Running the Web App](#running-the-web-app)
- [Deployment (Render)](#deployment-render)

## Project Structure

- **Web App & Inference**
  - `api.py` — FastAPI server running ONNX Runtime (`CPUExecutionProvider`)
  - `static/index.html` — Mobile-friendly HTML5 Canvas frontend
  - `preprocess.py` — Vectorized MNIST preprocessing pipeline (`28×28` grayscale tensor)
  - `best_model.onnx` — Exported ONNX model weights
  - `requirements.txt` — Minimal runtime dependencies for serving
- **Training & Export**
  - `model.py` — PyTorch `CNNModel` and `CustomDataset` definitions
  - `load_data.py` — Downloads MNIST train/test splits
  - `train.py` — Trains `CNNModel` and saves `best_model.pth`
  - `evaluate.py` — Evaluates `best_model.pth` on the MNIST test set
  - `export_onnx.py` — Exports `best_model.pth` to `best_model.onnx` and verifies parity
  - `best_params.pkl` — Best CNN hyperparameters

## Build Requirements

- **Operating System:** Linux / Windows / macOS
- **Python:** 3.10+
- **Web App / Inference (CPU):** Dependencies listed in `requirements.txt` (`fastapi`, `uvicorn`, `onnxruntime`, `numpy`, `pillow`)
- **Training & ONNX Export (optional, CPU or GPU):** `torch`, `torchvision`, `onnx`, `onnxscript`

## Environment Building

### Windows
Create a virtual environment:
```powershell
python -m venv .venv
```
Activate the environment:
```powershell
.venv\Scripts\Activate.ps1
```
For Command Prompt (CMD):
```cmd
.venv\Scripts\activate
```

### Linux
Create a virtual environment:
```bash
python3 -m venv .venv
```
Activate the environment:
```bash
source .venv/bin/activate
```

### macOS
Create a virtual environment:
```bash
python3 -m venv .venv
```
Activate the environment:
```bash
source .venv/bin/activate
```

### Install Dependencies

After activating the virtual environment, upgrade `pip` and install runtime dependencies:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If you also want to train, evaluate, or re-export the ONNX model locally, install PyTorch and ONNX export tools:
```bash
pip install torch torchvision onnx onnxscript
```

### Deactivate
To deactivate the virtual environment:
```bash
deactivate
```

## Model Building & ONNX Export

1. Download the MNIST dataset:
```bash
python load_data.py
```

2. Train the PyTorch CNN model (saves `best_model.pth`):
```bash
python train.py
```

3. Export the trained weights to ONNX (generates `best_model.onnx` and verifies numerical parity against PyTorch):
```bash
python export_onnx.py
```

## Model Evaluation

Evaluate the trained PyTorch model on the MNIST test set:
```bash
python evaluate.py
```

## Running the Web App

Start the FastAPI + ONNX Runtime server locally:
```bash
uvicorn api:app --reload
```

Then open `http://127.0.0.1:8000` in your browser (works on both desktop and mobile touchscreens).

### API Endpoints
- `GET /` — Serves the HTML5 Canvas drawing UI (`static/index.html`)
- `GET /health` — Health check endpoint (`{"status": "ok"}`)
- `POST /predict` — Accepts `{"image": "<base64 PNG data URL>"}` and returns the predicted digit, confidence, all 10 class probabilities, inference time (`inference_ms`), and the `28×28` preprocessed input preview

## Deployment (Render)

**Live App:** [https://handwritten-digit-recognizer-yspb.onrender.com/](https://handwritten-digit-recognizer-yspb.onrender.com/)

Configure your Render Web Service with:
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
- **Health Check Path:** `/health`
