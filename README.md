# 🚗 Car Price Prediction using Machine Learning

<p align="center">

  <img src="https://img.shields.io/badge/Python-3.x-blue?style=for-the-badge&logo=python" alt="Python">

  <img src="https://img.shields.io/badge/Machine%20Learning-Regression-orange?style=for-the-badge" alt="Machine Learning">

  <img src="https://img.shields.io/badge/XGBoost-Regression-red?style=for-the-badge" alt="XGBoost">

  <img src="https://img.shields.io/badge/Scikit--Learn-ML-yellow?style=for-the-badge&logo=scikit-learn" alt="Scikit-Learn">

  <img src="https://img.shields.io/badge/Streamlit-Deployed-FF4B4B?style=for-the-badge&logo=streamlit" alt="Streamlit">

</p>

<p align="center">
  <b>🚘 An end-to-end Machine Learning project for predicting used car prices.</b>
</p>

---

## 🌟 Project Overview

**Car Price Prediction** is an end-to-end Machine Learning regression project developed to estimate the selling price of used cars based on different vehicle characteristics.

The project covers the complete Machine Learning workflow:

> 📂 Data Collection → 🧹 Data Preprocessing → 📊 EDA → ⚙️ Feature Engineering → 🤖 Model Building → 📈 Evaluation → 🔁 Cross-Validation → 🎯 Hyperparameter Tuning → 🚀 Deployment

Multiple regression algorithms were trained and compared, with **XGBoost Regression** achieving the best overall performance among the tested models.

The trained model was then integrated into an interactive **Streamlit web application**, allowing users to enter car details and receive an estimated selling price.

---

# 🎯 Objectives

The main objectives of this project are:

- Predict the selling price of used cars.
- Understand the factors affecting car prices.
- Perform complete data preprocessing.
- Analyze the dataset using Exploratory Data Analysis.
- Transform categorical variables into numerical features.
- Compare multiple Machine Learning regression algorithms.
- Evaluate models using different regression metrics.
- Perform 5-Fold Cross-Validation.
- Perform hyperparameter tuning.
- Select the best-performing model.
- Save the trained model for deployment.
- Build an interactive Streamlit prediction application.

---

# 📊 Dataset

The dataset contains information about used cars and their selling prices.

### 🔑 Main Features

| Feature | Description |
|---|---|
| `Year` | Manufacturing year of the car |
| `Kilometers_Driven` | Total kilometers driven |
| `Location` | City/location of the car |
| `Fuel_Type` | Type of fuel used |
| `Transmission` | Manual or Automatic |
| `Owner_Type` | Previous ownership information |
| `Mileage` | Mileage of the vehicle |
| `Engine` | Engine capacity in CC |
| `Power` | Maximum power in bhp |
| `Seats` | Number of seats |
| `Price` | Selling price — Target Variable |

### 🎯 Target Variable

```text
Price
