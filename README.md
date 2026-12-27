# 🧠 Innomatics Research Labs – Coaching ANN Module

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/Deep%20Learning-ANN-orange" />
  <img src="https://img.shields.io/badge/TensorFlow-2.20.0-FF6F00?logo=tensorflow" />
  <img src="https://img.shields.io/badge/Keras-Deep%20Learning-red?logo=keras" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter" />
  <img src="https://img.shields.io/badge/Status-Completed-success" />
</p>

## 📌 About This Repository

Welcome to my **Innomatics Research Labs Coaching – Artificial Neural Network (ANN) Module** repository!

This repository contains my learning activities, practical implementations, assignments, and projects completed as part of the ANN module.

The primary objective is to understand Artificial Neural Networks and apply deep learning techniques to real-world machine learning problems using Python, TensorFlow, and Keras.

It demonstrates the practical implementation of neural networks, model training, evaluation, regularization, and prediction.

---

# 🏠 Featured Project: Real Estate Valuation Prediction Using ANN

## 📖 Project Overview

Real estate valuation is an important task in the property market. Property prices are influenced by several factors, including house age, geographical location, transportation accessibility, and nearby facilities.

This project develops an **Artificial Neural Network (ANN) regression model** to predict the house price per unit area using property-related features.

The project uses the Real Estate Valuation dataset from the UCI Machine Learning Repository.

### 🎯 Project Objectives

- Understand and analyze real estate valuation data.
- Perform Exploratory Data Analysis (EDA).
- Identify relationships between property features and house prices.
- Prepare and scale input features for ANN training.
- Build an Artificial Neural Network using TensorFlow and Keras.
- Train and evaluate ANN regression models.
- Compare original and regularized ANN architectures.
- Select and save the best-performing model.
- Load the saved model and verify predictions.

## 📊 Dataset Information

**Dataset:** Real Estate Valuation Data Set

**Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/477/real+estate+valuation+data+set)

| Description | Details |
|---|---|
| Total records | 414 |
| Total columns | 8 |
| Input features | 6 |
| Target variable | House price of unit area |
| Missing values | 0 |
| Duplicate records | 0 |
| Learning type | Supervised Learning |
| Problem type | Regression |

### Dataset Features

| Feature | Description |
|---|---|
| X1 transaction date | Transaction date |
| X2 house age | Age of the house |
| X3 distance to the nearest MRT station | Distance to the nearest MRT station |
| X4 number of convenience stores | Number of nearby convenience stores |
| X5 latitude | Geographic latitude |
| X6 longitude | Geographic longitude |
| Y house price of unit area | Target variable |

The `No` column is excluded because it is only a record identifier.

## 🔄 Project Workflow

The project follows an end-to-end machine learning workflow:

1. Problem Statement
2. Data Collection
3. Data Understanding
4. Data Cleaning
5. Exploratory Data Analysis (EDA)
6. Feature Selection
7. Train-Test Split
8. Feature Scaling
9. Original ANN Model Development
10. Model Compilation
11. Model Training
12. Model Evaluation
13. Regularized ANN Development
14. Model Comparison
15. Final Model Selection
16. Model Saving and Loading
17. Prediction Verification
18. Conclusion

## 📈 Exploratory Data Analysis

The following visualizations and analysis techniques were performed:

- Target variable distribution analysis.
- Numerical feature distribution analysis.
- Correlation heatmap.
- Feature-versus-target scatterplots.
- Boxplots for potential outlier detection.
- Statistical analysis of input features.

### Key EDA Findings

- Distance to the nearest MRT station has a negative correlation with house price (-0.6736).
- Number of convenience stores has a positive correlation (0.5710).
- Latitude and longitude also show positive correlations with the target.
- Potential outliers were investigated and retained because they may represent genuine property and geographical observations.

## 🧠 ANN Model Architecture

The original ANN model consists of three Dense layers.

| Layer | Configuration |
|---|---|
| Input Layer | 6 input features |
| Hidden Layer 1 | 64 neurons, ReLU |
| Hidden Layer 2 | 32 neurons, ReLU |
| Output Layer | 1 neuron, Linear |

**Total trainable parameters:** 2,561

### Model Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss Function | Mean Squared Error (MSE) |
| Evaluation Metric | Mean Absolute Error (MAE) |
| Epochs | 100 |
| Batch Size | 32 |
| Validation Split | 20% |

### Regularization Techniques

A second ANN model was developed using:

- Dropout (0.2)
- EarlyStopping
- ModelCheckpoint

These techniques were introduced to investigate the effect of regularization on model generalization.

## 📊 Model Evaluation

Both ANN models were evaluated using the following regression metrics:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

### Model Comparison

| Model | MAE ↓ | MSE ↓ | RMSE ↓ | R² Score ↑ |
|---|---:|---:|---:|---:|
| Original ANN | **5.1043** | **46.0299** | **6.7845** | **0.7256** |
| Regularized ANN | 5.2605 | 48.2674 | 6.9475 | 0.7123 |

### 🏆 Final Model Selection

The **Original ANN** was selected as the final model because it achieved better overall performance across MSE, RMSE, and R², as well as a lower MAE.

### Final Model Performance

| Evaluation Metric | Score |
|---|---:|
| MAE | 5.1043 |
| MSE | 46.0299 |
| RMSE | 6.7845 |
| R² Score | 0.7256 |

The final model explains approximately **72.56% of the variation** in house price per unit area on the test dataset.

## 💾 Model Saving and Loading

The selected ANN model and fitted StandardScaler were saved for future predictions.

**Saved files:**

- `real_estate_ann_model.keras` – Trained ANN model.
- `real_estate_scaler.pkl` – Fitted feature scaler.

The saved model was loaded successfully, and its predictions were verified against the original model predictions.

## 🛠️ Technologies and Tools Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | Jupyter Notebook |
| Data Manipulation | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Model Persistence | Joblib |
| Version Control | Git, GitHub |

## 📂 Repository Contents

This repository serves as the workspace for the Innomatics Research Labs Coaching ANN Module.

It includes the practical notebooks, learning exercises, and project-related resources maintained as part of the module.

The featured Real Estate Valuation Prediction project demonstrates the application of ANN to a regression problem.

## 📚 Key Concepts Learned

Through this project, I gained practical experience with:

- Artificial Neural Network fundamentals.
- Input, hidden, and output layers.
- Activation functions such as ReLU and Linear.
- Forward propagation and backpropagation.
- Optimizers and loss functions.
- Neural network training and validation.
- Feature scaling.
- Regression evaluation metrics.
- Dropout regularization.
- Early stopping and model checkpointing.
- Model persistence and prediction verification.

## 🎯 Learning Outcomes

- Developed an understanding of deep learning fundamentals.
- Built and trained ANN regression models.
- Applied regularization techniques to neural networks.
- Evaluated and compared model performance.
- Practiced saving and loading trained deep learning models.
- Strengthened practical Python and machine learning skills.

## 🙏 Acknowledgements

I would like to thank **Innomatics Research Labs** for providing the opportunity to learn and practice Artificial Neural Networks through hands-on assignments and project implementations.

I also acknowledge the UCI Machine Learning Repository for providing the Real Estate Valuation dataset used in this project.

---

## 👩‍💻 Author

**Bhuvaneshwari Rebba**

- 🐙 GitHub: [Bhuvaneshwari244](https://github.com/Bhuvaneshwari244)
- 📂 Repository: [Innomatics Research Labs Coaching ANN Module](https://github.com/Bhuvaneshwari244/Innomatics_Research_Labs_Coaching_ANN_Module)

---

<p align="center">
  ⭐ If you find this repository useful, consider giving it a star!
</p>

<p align="center">
  **Learning • Building • Experimenting • Growing 🚀**
</p>
