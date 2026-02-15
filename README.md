# 📊 Customer Churn Prediction

## Problem Statement

A telecom company wants to **predict customer churn** to reduce customer attrition and improve retention strategies. Churn occurs when a customer stops using the company’s services.  

**Objective:** Discover the relationship between customer demographics, account information, and service usage features to predict whether a customer will **churn**.  

This is a **binary classification problem**:  

- `Churn = Yes` → Customer will leave  
- `Churn = No` → Customer will stay  

---

## Dataset Overview

- **Number of records:** ~7,000–8,000 customers  
- **Number of features:** 20  
- **Target column:** `Churn`  
- **Feature types:** Mix of categorical, binary, and numerical features  

### Feature Categories

| Category             | Features |
|---------------------|----------|
| Customer Info       | customerID, gender, SeniorCitizen, Partner, Dependents |
| Account Info        | tenure, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges |
| Services            | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |

> **Note:** Features like tenure, contract type, and monthly charges are important indicators of churn behavior.

---

## Model Comparison

The following table summarizes model performance metrics for predicting churn:

| ML Model Name       | Accuracy | AUC    | Precision | Recall  | F1 Score | MCC    |
|--------------------|---------|--------|-----------|---------|----------|--------|
| Logistic Regression | 0.7854  | 0.8307 | 0.6208    | 0.4947  | 0.5506   | 0.4166 |
| Decision Tree       | 0.7306  | 0.6610 | 0.4936    | 0.5160  | 0.5046   | 0.3199 |
| KNN                 | 0.7406  | 0.7571 | 0.5121    | 0.5107  | 0.5114   | 0.3348 |
| Naive Bayes         | 0.7377  | 0.8127 | 0.5046    | 0.7273  | 0.5958   | 0.4260 |
| Random Forest       | 0.7861  | 0.8113 | 0.6318    | 0.4679  | 0.5376   | 0.4101 |
| XGBoost             | 0.7640  | 0.8076 | 0.5652    | 0.4866  | 0.5230   | 0.3692 |

> ✅ **Metrics Explanation:**  
> - **Accuracy:** Fraction of correctly predicted churn/non-churn customers  
> - **Precision:** How many predicted churned customers actually churned  
> - **Recall:** How many actual churned customers were correctly predicted  
> - **F1 Score:** Balance between precision and recall  
> - **MCC:** Balanced measure for binary classification  
> - **AUC:** Ability to distinguish churners from non-churners  

---

## Observations on Model Performance

### Logistic Regression
- Strong baseline model (~78.5% accuracy)  
- Linear decision boundaries may limit capturing complex customer behavior patterns  
- Performs reasonably but may misclassify some churners  

### Decision Tree
- Moderate performance (~73%)  
- Captures non-linear interactions between services and account features  
- Can overfit, especially with small or highly specific splits  

### KNN
- Good performance (~74%)  
- Distance-based model captures clusters of churners vs non-churners  
- May be slow for large datasets  

### Naive Bayes
- Decent baseline (~73.7% accuracy)  
- Performs well when features are independent  
- Less effective when features are correlated (e.g., contract type and payment method)  

### Random Forest
- Strong performance (~78.6% accuracy)  
- Reduces overfitting of a single decision tree  
- Balanced precision, recall, and MCC  

### XGBoost
- High accuracy (~76.4%)  
- Handles complex feature interactions and class imbalance well  
- Performs robustly with low misclassification  

---

## Conclusion

- **Best model:** **Random Forest** – strong, balanced performance suitable for production  
- **Alternative model:** **XGBoost** – good for complex datasets and feature interactions  
- **Baseline models:** Logistic Regression and Naive Bayes – useful for interpretability and fast deployment  
- **Less suitable:** KNN – good accuracy but computationally expensive on large datasets  

**Recommendation:**  
For predicting telecom customer churn, **Random Forest** is most suitable, while **XGBoost** is a strong alternative for robust, production-ready deployment.

---

## Visual Summary (Optional)

You can include:  

- **Confusion matrices** for each model  
- **ROC curves** to compare AUC  
- **Feature importance plots** from Random Forest or XGBoost  

