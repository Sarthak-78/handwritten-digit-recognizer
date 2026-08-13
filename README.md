# Handwritten Digit Recognizer

**Author**: Sarthak | IIT Patna    
**Objective**: Learning about MLPs and CNN Models

## Overview

This repository presents the model trained for handwritten digit recognition built using custom CNN Model, on MNIST dataset. 
The model predicts handwritten digits from **0 to 9**, with an accuracy of ***99.5%**.


## Table of Contents

- [Build Requirements](#build-requirements)
- [Environment Building](#environment-building)
- [Model Building](#model-building)
- [Model Evaluation and Metrics](#model-evaluation-and-metrics)
- [Model Testing](#model-testing)

## Build Requirements

- **Operating System:** Ubuntu 24.04 LTS/ Ubuntu 26.04 LTS / Windows / macOS
- **Python:** 3.13.7
- **PyTorch:** 2.13.0+cu130
- **Hardware:** CPU or GPU
- Other Python libraries listed in 'requirements.txt'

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
source .venv/bin/activatee
```

### Install Dependencies

After activating the virtual environment, upgrade the pip package installer and install required dependencies:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Deactivate
To deactivate the virtual environment:
```bash
deactivate
```

## Model Building  
1. Load the data:
```bash
python load_data.py
```
2. (Optional) Fine-tune the model parameters:
3. Finetuning process involves hyperparameter tuning over various model parameters, using Bayesian Optimization. Each tuning step runs 3 trials of optimization.
```bash
python hptune.py
```
4. Load the model:
```bash
python model.py
```
5. Train the model:
```bash
python train.py
```

## Model Evaluation and Metrics
After training the model, you can evaluate the model for its performance over new data.
```bash
python evaluate.py
```

## Model Testing
Model can be tested over user input as a web service using streamlit interface.
For faster predictions, run the model over GPU.
```bash
streamlit run app.py
```
