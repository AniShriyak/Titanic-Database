# 🚢 Titanic Survival Prediction — Neural Network (PyTorch)

This project explores the Titanic dataset using a **Neural Network built with PyTorch**, starting from data understanding and preprocessing to model training and evaluation.

The main goal of this project is to understand how data preprocessing and feature preparation impact neural network performance on structured datasets.

---

# 📊 Project Overview

This notebook includes a complete workflow:

- Exploratory Data Analysis (EDA)
- Data cleaning
- Handling missing values
- Feature encoding
- Data visualization
- Neural Network model building
- Model training and prediction
- Accuracy evaluation

The focus was not only on model building but also on **understanding the dataset before training**.

---

# 📂 Dataset

Dataset Used:
**Titanic — Machine Learning from Disaster**

Key Features:

- Passenger Class (Pclass)
- Sex
- Age
- SibSp (Siblings/Spouses aboard)
- Parch (Parents/Children aboard)
- Fare
- Embarked
- Survival (Target Variable)

---

# 🔍 Exploratory Data Analysis (EDA)

Performed visualization and analysis using:

- Seaborn
- Matplotlib

Key EDA Steps:

- Survival distribution analysis
- Survival comparison across:
  - Gender
  - Passenger class
  - Age groups
- Missing value detection
- Feature relationship visualization

Purpose:
To identify meaningful patterns before building the model.

---

# 🧹 Data Preprocessing

Several preprocessing steps were applied:

### Missing Value Handling
- Filled missing Age values
- Processed missing Embarked values
- Dropped irrelevant features where required

### Feature Engineering
- Converted categorical variables:
  - Sex → Numerical encoding
  - Embarked → Encoded values
- Selected relevant features

### Data Preparation
- Converted data into tensors
- Prepared input features and labels
- Normalized selected values where needed

---

# 🧠 Neural Network Model

Framework Used:
**PyTorch**

Model Type:
**Feedforward Neural Network**

Libraries Used:

```python
import torch
import torch.nn as nn
