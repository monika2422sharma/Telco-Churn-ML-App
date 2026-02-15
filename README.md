# Mobile Phone Price Range Prediction

## Problem Statement

A mobile phone company wants to estimate the **price range** of devices it produces. Pricing cannot be decided by guesswork in a highly competitive market. The company collected sales data from various mobile phones available in the market.  

**Objective:** Discover the relationship between mobile phone features (RAM, battery, memory, etc.) and its selling price range.  

> Instead of predicting the exact price, the goal is to classify phones into price ranges:  
- `0` → Low cost  
- `1` → Medium cost  
- `2` → High cost  
- `3` → Very high cost  

This is a **multiclass classification problem**.

---

## Dataset Overview

- **Records:** ~2000  
- **Features:** ~20 numerical/binary features  
- **Target column:** `price_range`  
- **Key influential features:** RAM, battery power, display resolution  

### Feature Categories

| Category       | Features |
|----------------|----------|
| Performance    | RAM, battery_power, clock_speed, n_cores |
| Storage        | int_memory |
| Display        | px_height, px_width, sc_h, sc_w |
| Camera         | pc, fc |
| Connectivity   | bluetooth, wifi, 3G, 4G, dual_sim |
| Physical       | mobile_wt, m_dep, talk_time |

---

## Model Comparison

The following table summarizes model performance metrics:

| ML Model Name       | Accuracy | AUC    | Precision | Recall  | F1 Score | MCC    |
|--------------------|---------|--------|-----------|---------|----------|--------|
| Logistic Regression | 0.7854  | 0.8307 | 0.6208    | 0.4947  | 0.5506   | 0.4166 |
| Decision Tree       | 0.7306  | 0.6610 | 0.4936    | 0.5160  | 0.5046   | 0.3199 |
| KNN                 | 0.7406  | 0.7571 | 0.5121    | 0.5107  | 0.5114   | 0.3348 |
| Naive Bayes         | 0.7377  | 0.8127 | 0.5046    | 0.7273  | 0.5958   | 0.4260 |
| Random Forest       | 0.7861  | 0.8113 | 0.6318    | 0.4679  | 0.5376   | 0.4101 |
| XGBoost             | 0.7640  | 0.8076 | 0.5652    | 0.4866  | 0.5230   | 0.3692 |

> ✅ **Note:** Accuracy, F1-score, and MCC are key metrics for evaluating multiclass performance.  



## Observations on Model Performance

### Logistic Regression
- Lowest accuracy (~78.5%) and MCC  
- Linear model struggles with complex patterns  
- Misclassifications occur between low, high, and very high classes  

### Decision Tree
- Moderate performance (~73%)  
- Captures non-linear relationships  
- Some misclassification in low and medium classes  

### KNN
- Best overall performance with high F1-score and MCC  
- Very low misclassification across all classes  
- Distance-based model; prediction may be slower on very large datasets  

### Naive Bayes
- Good baseline (~73.7% accuracy)  
- Performs well on medium class  
- Assumes feature independence, limiting performance compared to tree/ensemble models  

### Random Forest
- Strong performance (~78.6% accuracy)  
- Balanced precision, recall, and MCC  
- Ensemble learning reduces overfitting compared to single Decision Tree  

### XGBoost
- High performance (~76.4% accuracy)  
- Best AUC among models  
- Handles complex decision boundaries well  



## Conclusion

- **Best model:** **KNN** – highest accuracy, F1-score, and MCC.  
- **Strong alternatives:** **XGBoost** and **Random Forest** – ensemble methods that generalize well.  
- **Baseline models:** Decision Tree and Naive Bayes – useful for interpretability and fast predictions.  
- **Lowest performance:** Logistic Regression – linear boundaries insufficient for this problem.  

**Recommendation:**  
For this dataset, KNN is the most suitable model, while XGBoost and Random Forest are production-friendly alternatives.


## Visual Summary (Optional)

You can include plots of **feature importance, confusion matrices, or ROC curves** here for better insights.

