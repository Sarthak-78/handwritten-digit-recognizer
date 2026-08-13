# Handwritten Digit Recognizer

**Author**: Sarthak | IIT Patna    
**Objective**: Learning about MLPs and CNN Models

## Overview

This repository presents the model trained for handwritten digit recognition built using custom CNN Model, on MNIST dataset. 
The model predicts handwritten digits from **0 to 9**, with an accuracy of ***99.5%**.


## Table of Contents

- [Tech Stack Used](#tech-stack-used)
- [Environment Building](#environment-building)
- [Model Architecture](#model-architecture)
- [Model Building](#model-building)
- [Model Evaluation and Metrics](#model-evaluation-and-metrics)
- [Model Testing](#model-testing)
- [References](#references)

## Tech Stack Used

- Ubuntu 26.04 LTS
- Python 3.13.7
- PyTorch 2.13.0_cu130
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

After activating the virtual environment:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Deactivate
To deactivate the virtual environment:
```bash
deactivate
```
