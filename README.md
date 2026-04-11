# 🚢 Titanic Survival Prediction — Model Comparison Study

This repository explores multiple machine learning approaches to predict passenger survival on the Titanic dataset.  
The project focuses on understanding how **model selection impacts performance**, especially when working with **small structured datasets**.

The workflow progresses through different modeling strategies:

1. Neural Network (PyTorch)
2. Ensemble Models (Random Forest, XGBoost, LightGBM)
3. Rule-Based Model *(coming soon)*

The objective is not only to achieve good accuracy, but to **understand model suitability for tabular data**.

---

# 📊 Project Objective

The Titanic dataset is a classic binary classification problem involving structured passenger data.

This project aims to:

- Understand dataset patterns using EDA
- Apply preprocessing and feature engineering
- Train different machine learning models
- Compare performance across models
- Analyze model behavior on small datasets

---

# 📂 Dataset

Dataset Used:  
**Titanic — Machine Learning from Disaster**

Target Variable:

- `Survived` (0 = Did Not Survive, 1 = Survived)

Key Input Features:

- Passenger Class (`Pclass`)
- Sex (`Sex`)
- Age (`Age`)
- Fare (`Fare`)
- Siblings/Spouses (`SibSp`)
- Parents/Children (`Parch`)
- Embarked Location (`Embarked`)

---

# 🔍 Exploratory Data Analysis (EDA)

EDA was performed using:

- **Seaborn**
- **Matplotlib**

Key analyses included:

- Survival distribution visualization
- Survival comparison by gender
- Survival comparison by passenger class
- Identification of missing values
- Feature relationship analysis

Purpose:

To identify meaningful patterns before model training.

---

# 🧹 Data Preprocessing

Several preprocessing steps were implemented:

## Missing Value Handling

- Filled missing `Age` values
- Processed missing `Embarked` values
- Removed irrelevant columns

## Feature Encoding

Categorical variables were converted into numerical format:

- `Sex` → Label Encoding
- `Embarked` → Label Encoding

## Data Preparation

- Selected relevant features
- Converted data into numerical arrays
- Prepared datasets for model training

---

# 🧠 Neural Network Model (Week 1)

Framework Used:

**PyTorch**

Model Type:

**Feedforward Neural Network**

Key Components:

- Loss Function: `BCELoss`
- Optimizer: `Adam`
- Manual epoch tuning
- Loss tracking across epochs

### Training Observations

While training the neural network, several important behaviors were observed:

- Neural networks showed **overfitting tendencies** on this relatively small dataset.
- Model performance was sensitive to the number of epochs.
- Increasing epochs beyond a point did not improve generalization.
- Training required careful monitoring of loss trends.

### Performance

**Neural Network Accuracy:**  
~**75%**

### Key Insight

This experiment highlighted that **neural networks may introduce unnecessary complexity** for small tabular datasets, where simpler models may achieve similar or better performance.

---

# 🌲 Ensemble Models (Week 2)

To address limitations observed with neural networks, ensemble-based models were implemented.

Models Used:

- Random Forest
- XGBoost
- LightGBM

Libraries Used:

```python
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb
