 
# 🏡 Real Estate Valuation Prediction Using Artificial Neural Networks (ANN)

### Deep Learning | Regression | TensorFlow | Keras | Python

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.x-blue?logo=python" />
  <img src="https://img.shields.io/badge/TensorFlow-2.20.0-orange?logo=tensorflow" />
  <img src="https://img.shields.io/badge/Keras-Deep%20Learning-red?logo=keras" />
  <img src="https://img.shields.io/badge/Scikit--Learn-Preprocessing-F7931E?logo=scikitlearn" />
  <img src="https://img.shields.io/badge/Problem-Regression-success" />
  <img src="https://img.shields.io/badge/Status-Completed-brightgreen" />
</p>

---

## 📌 Project Overview

Real estate valuation is influenced by several factors, including property age, geographical location, transportation accessibility, and nearby facilities.

The objective of this project is to develop an **Artificial Neural Network (ANN)** model that predicts the price of a residential property per unit area using property-related features.

This project demonstrates an end-to-end deep learning workflow, covering data exploration, preprocessing, ANN architecture development, model training, evaluation, regularization, model comparison, and model persistence.

## 🎯 Problem Statement

Develop a deep learning regression model that predicts the house price per unit area based on property characteristics and geographical information.

The project compares an Original ANN model with a Regularized ANN model to identify the better-performing model.

## 🎯 Project Objectives

- Understand and analyze real estate valuation data.
- Perform Exploratory Data Analysis (EDA).
- Identify relationships between property features and house prices.
- Prepare input features for neural network training.
- Develop an ANN regression model using TensorFlow and Keras.
- Apply Dropout regularization to investigate overfitting.
- Implement EarlyStopping and ModelCheckpoint.
- Evaluate and compare model performance.
- Save and reload the selected model for future predictions.

---

## 📂 Dataset Information

**Dataset:** Real Estate Valuation Dataset  
**Source:** UCI Machine Learning Repository

- Total records: **414**
- Total columns: **8**
- Input features: **6**
- Target variable: **1**
- Missing values: **0**
- Duplicate records: **0**

### Dataset Features

| Feature | Description |
|---|---|
| `No` | Record identification number |
| `X1 transaction date` | Date of the real estate transaction |
| `X2 house age` | Age of the house |
| `X3 distance to the nearest MRT station` | Distance to the nearest MRT station |
| `X4 number of convenience stores` | Number of nearby convenience stores |
| `X5 latitude` | Geographic latitude |
| `X6 longitude` | Geographic longitude |
| `Y house price of unit area` | Target variable |

**Target Variable:** `Y house price of unit area`

The `No` column is excluded from model training because it is an identifier rather than a meaningful predictive feature.

---

## 🔄 Project Workflow

<p align="center">
  <img src="images/ann_workflow.png" alt="Real Estate Valuation ANN Project Workflow" width="850"/>
</p>

### Workflow Steps

1. **Problem Definition** – Identify the real estate price prediction problem.
2. **Data Collection** – Load the UCI Real Estate Valuation dataset.
3. **Data Understanding** – Examine dataset structure, data types, and statistical summaries.
4. **Data Cleaning** – Check missing values and duplicate records.
5. **Exploratory Data Analysis** – Analyze distributions, correlations, relationships, and outliers.
6. **Feature Selection** – Separate six input features and the target variable.
7. **Train-Test Split** – Divide the dataset into 80% training and 20% testing data.
8. **Feature Scaling** – Apply StandardScaler to standardize input features.
9. **Original ANN Development** – Build the baseline neural network.
10. **Model Training** – Train the network using the Adam optimizer.
11. **Model Evaluation** – Evaluate predictions using regression metrics.
12. **Regularized ANN Development** – Add Dropout and training callbacks.
13. **Model Comparison** – Compare original and regularized ANN performance.
14. **Final Model Selection** – Select the better-performing model.
15. **Model Persistence** – Save and reload the selected ANN model and scaler.
16. **Prediction Verification** – Verify that the loaded model reproduces the original predictions.

---

## 🧠 ANN Architecture

The project implements a feedforward Artificial Neural Network using TensorFlow and Keras.

### Original ANN Architecture

<p align="center">
  <img src="images/original_ann_architecture.png" alt="Original ANN Architecture" width="750"/>
</p>

| Layer | Configuration | Activation |
|---|---|---|
| Input Layer | 6 features | — |
| Hidden Layer 1 | 64 neurons | ReLU |
| Hidden Layer 2 | 32 neurons | ReLU |
| Output Layer | 1 neuron | Linear |

**Total Trainable Parameters:** 2,561

### Activation Functions

**ReLU (Rectified Linear Unit)**

Introduces non-linearity into the hidden layers, allowing the ANN to learn complex patterns.

**Linear Activation**

Used in the output layer because the project predicts a continuous numerical value.

### Model Compilation

| Component | Configuration |
|---|---|
| Optimizer | Adam |
| Loss Function | Mean Squared Error (MSE) |
| Evaluation Metric | Mean Absolute Error (MAE) |
| Epochs | 100 |
| Batch Size | 32 |
| Validation Split | 20% |

---

## ⚙️ Techniques and Methods Used

### 1. Exploratory Data Analysis (EDA)

- Target variable distribution analysis
- Numerical feature distribution analysis
- Correlation matrix and heatmap
- Feature-target scatter plots
- Boxplots for potential outlier detection
- Interquartile Range (IQR) method

### 2. Data Preprocessing

- Removal of the record identifier from input features
- Separation of independent and dependent variables
- 80:20 train-test split
- StandardScaler for feature standardization
- Random state for reproducibility

### 3. Artificial Neural Network

- Feedforward neural network
- Dense layers
- ReLU activation
- Linear output activation
- Adam optimization
- MSE loss function
- Backpropagation-based learning

### 4. Regularization Techniques

A second ANN model was developed using:

- **Dropout (0.2):** Randomly disables 20% of neuron outputs during training.
- **EarlyStopping:** Stops training when validation loss stops improving.
- **ModelCheckpoint:** Saves the best model based on validation loss.

### 5. Model Evaluation

The following regression metrics are used:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

---

## 📊 Exploratory Data Analysis

The following visualizations were used to understand the dataset:

<p align="center">
  <img src="images/target_distribution.png" alt="Target Variable Distribution" width="48%"/>
  <img src="images/correlation_heatmap.png" alt="Correlation Heatmap" width="48%"/>
</p>

<p align="center">
  <img src="images/feature_distributions.png" alt="Numerical Feature Distributions" width="48%"/>
  <img src="images/feature_scatterplots.png" alt="Feature vs Target Scatterplots" width="48%"/>
</p>

### Important Correlation Findings

| Feature | Correlation with House Price |
|---|---:|
| Distance to nearest MRT station | -0.6736 |
| Number of convenience stores | +0.5710 |
| Latitude | +0.5463 |
| Longitude | +0.5233 |
| House age | -0.2106 |
| Transaction date | +0.0875 |

**Key Observation:** Distance to the nearest MRT station has the strongest negative correlation with house price, while the number of convenience stores has the strongest positive correlation.

---

## 📈 Model Performance and Comparison

Two ANN models were developed and evaluated using the same test dataset.

### Original ANN

| Evaluation Metric | Score |
|---|---:|
| MAE | **5.1043** |
| MSE | **46.0299** |
| RMSE | **6.7845** |
| R² Score | **0.7256** |

### Regularized ANN

| Evaluation Metric | Score |
|---|---:|
| MAE | 5.2605 |
| MSE | 48.2674 |
| RMSE | 6.9475 |
| R² Score | 0.7123 |

### Model Comparison

| Metric | Original ANN | Regularized ANN |
|---|---:|---:|
| MAE ↓ | **5.1043** | 5.2605 |
| MSE ↓ | **46.0299** | 48.2674 |
| RMSE ↓ | **6.7845** | 6.9475 |
| R² Score ↑ | **0.7256** | 0.7123 |

<p align="center">
  <img src="images/model_comparison.png" alt="Original ANN vs Regularized ANN Comparison" width="800"/>
</p>

### Final Model Selection

The **Original ANN** was selected as the final model because it achieved:

- Lower MAE
- Lower MSE
- Lower RMSE
- Higher R² Score

The Original ANN explains approximately **72.56% of the variation** in house price per unit area on the test dataset.

Although the Regularized ANN included additional regularization techniques, it did not outperform the original model in this experiment.

---

## 📉 Model Evaluation Visualizations

<p align="center">
  <img src="images/training_validation_loss.png" alt="Training and Validation Loss" width="48%"/>
  <img src="images/actual_vs_predicted.png" alt="Actual vs Predicted Values" width="48%"/>
</p>

<p align="center">
  <img src="images/residual_analysis.png" alt="Residual Analysis" width="650"/>
</p>

These visualizations help assess model learning, prediction accuracy, and residual patterns.

---

## 💾 Model Saving and Loading

The selected ANN model and fitted StandardScaler are saved separately.

| File | Description |
|---|---|
| `real_estate_ann_model.keras` | Saved Original ANN model |
| `real_estate_scaler.pkl` | Saved StandardScaler |
| `best_real_estate_ann.keras` | Best regularized ANN checkpoint |

The saved model and scaler are loaded to verify that the model can be reused without retraining.

Prediction verification is performed using `numpy.allclose()` to compare the original and loaded model predictions.

**Verification Result:** `Predictions Match: True`

---

## 🛠️ Technologies and Libraries

| Technology / Library | Purpose |
|---|---|
| Python | Programming language |
| Jupyter Notebook | Development environment |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computations |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualizations |
| Scikit-learn | Train-test split, scaling, and evaluation |
| TensorFlow | Deep learning framework |
| Keras | ANN architecture and training |
| Joblib | Saving and loading preprocessing objects |

---

## 📁 Project Structure

```text
Real-Estate-Valuation-ANN/
│
├── Real Estate Valuation Prediction Using Artificial Neural Networks.ipynb
│
├── Real estate valuation data set.xlsx
│
├── real_estate_ann_model.keras
│
├── real_estate_scaler.pkl
│
├── best_real_estate_ann.keras
│
├── images/
│   ├── ann_workflow.png
│   ├── original_ann_architecture.png
│   ├── target_distribution.png
│   ├── feature_distributions.png
│   ├── correlation_heatmap.png
│   ├── feature_scatterplots.png
│   ├── training_validation_loss.png
│   ├── actual_vs_predicted.png
│   ├── residual_analysis.png
│   └── model_comparison.png
│
└── README.md
```

*Note: The image folder and filenames above are suggested organization. Add your actual exported notebook visualizations using these names, or update the image paths in this README to match your files.*

---

## 🚀 How to Run the Project

### 1. Clone the repository

```bash
git clone <your-repository-url>
```

### 2. Navigate to the project directory

```bash
cd Real-Estate-Valuation-ANN
```

### 3. Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn tensorflow openpyxl joblib jupyter
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

### 5. Open and execute the notebook

Open the Real Estate Valuation Prediction notebook and execute the cells sequentially.

Ensure that the dataset Excel file is available in the expected directory.

---

## 🔍 Key Learnings

Through this project, I gained practical experience in:

- Understanding supervised regression problems.
- Performing EDA on real-world datasets.
- Applying feature scaling before neural network training.
- Designing feedforward ANN architectures.
- Understanding activation functions and optimizers.
- Training neural networks using TensorFlow and Keras.
- Applying Dropout regularization.
- Implementing EarlyStopping and ModelCheckpoint.
- Evaluating regression models using multiple metrics.
- Comparing baseline and regularized models.
- Saving, loading, and verifying trained models.

---

## ⚠️ Limitations and Future Improvements

- The dataset contains only 414 observations, which limits the amount of information available for training.
- Additional property-related features could improve prediction quality.
- Hyperparameter tuning and alternative ANN architectures could be explored.
- Cross-validation could provide a more robust estimate of model performance.
- Further experiments could compare ANN performance with traditional regression and tree-based models.
- A deployment interface could be developed to accept property details and generate predictions.

---

## 🏁 Conclusion

This project demonstrates the application of Artificial Neural Networks to a real-world real estate valuation regression problem.

Starting from data understanding and exploratory analysis, the project follows a complete deep learning workflow, including preprocessing, ANN development, model training, evaluation, regularization, model comparison, and model persistence.

After evaluating both architectures, the Original ANN was selected as the final model, achieving an R² score of **0.7256** on the test dataset.

The project provided hands-on experience in developing, evaluating, and managing a neural network model using Python, TensorFlow, and Keras.

---

## 👩‍💻 Author

**Bhuvaneshwari Rebba**

Machine Learning | Deep Learning | Python | Data Science

<p align="left">
  <a href="https://github.com/Bhuvaneshwari244">
    <img src="https://img.shields.io/badge/GitHub-Profile-181717?logo=github" />
  </a>
</p>

⭐ If you find this project useful, feel free to explore the repository and share your feedback.

