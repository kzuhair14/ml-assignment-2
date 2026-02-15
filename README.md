# ML Assignment 2

## Problem Statement
Implement multiple machine learning classification models on a single dataset and deploy an interactive Streamlit web application to demonstrate model predictions and performance metrics.

## Dataset Description
Breast Cancer Wisconsin Dataset (from sklearn library)

- Number of instances: 569  
- Number of features: 30  
- Target: Binary classification (Malignant / Benign)

## Models Used
1. Logistic Regression  
2. Decision Tree Classifier  
3. K-Nearest Neighbors (KNN)  
4. Naive Bayes  
5. Random Forest (Ensemble)  
6. XGBoost (Ensemble)

## Evaluation Metrics Comparison

| Model | Accuracy | AUC | Precision | Recall | F1 | MCC |
|-----|---------|-----|----------|-------|----|----|
| Logistic Regression | 0.9736 | 0.9697 | 0.9722 | 0.9859 | 0.9790 | 0.9439 |
| Decision Tree | 0.9386 | 0.9369 | 0.9571 | 0.9437 | 0.9503 | 0.8701 |
| KNN | 0.9474 | 0.9440 | 0.9577 | 0.9577 | 0.9577 | 0.8880 |
| Naive Bayes | 0.9649 | 0.9581 | 0.9589 | 0.9859 | 0.9722 | 0.9253 |
| Random Forest | 0.9649 | 0.9581 | 0.9589 | 0.9859 | 0.9722 | 0.9253 |
| XGBoost | 0.9561 | 0.9510 | 0.9583 | 0.9718 | 0.9650 | 0.9064 |

## Observations

| Model | Observation |
|-----|------------|
| Logistic Regression | Performs extremely well due to linear separability of dataset. |
| Decision Tree | Slightly lower accuracy due to overfitting. |
| KNN | Good performance but sensitive to feature scaling. |
| Naive Bayes | Fast and stable with good accuracy. |
| Random Forest | Strong ensemble performance and robustness. |
| XGBoost | High accuracy and good generalization. |

## How to Run Locally



pip install -r requirements.txt  
streamlit run app.py

## Streamlit App Features

- Upload CSV file  
- Model selection dropdown  
- Display predictions  
- Confusion matrix  
- Classification report  
- Download sample test CSV

Project created for ML Assignment 2.


