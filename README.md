# Customer Churn Forecasting System

A production-grade predictive machine learning and customer retention analytics platform developed to forecast customer attrition on telecommunication subscription data using supervised classification, synthetic minority over-sampling (SMOTE), cost-benefit trade-off optimization, and real-time inference routing.

---

## Executive Summary

Customer acquisition costs (CAC) in subscription and telecommunications enterprises typically exceed customer retention costs by five to seven times. When a customer churns, the business loses both future recurring revenue and the initial capital expended to acquire the account. Proactively identifying at-risk accounts allows customer success teams to intervene strategically before cancellation occurs.

This project implements a complete, end-to-end customer churn intelligence solution trained on 7,043 customer accounts from the Telco Customer Churn benchmark dataset. Key components include:

1. **Exploratory Data Analysis (EDA):** Deep exploration of customer demographic profiles, contract commitments, payment channels, service bundles, and account tenure to surface core attrition drivers.
2. **Domain-Driven Feature Engineering:** Creation of continuous spend velocity metrics, service density counts, tenure cohort groupings, contract risk scores, and categorical encoding.
3. **Machine Learning Modeling:** Rigorous training and benchmarking across four diverse algorithms:
   - Balanced Logistic Regression (Linear baseline for high Recall screening)
   - Constrained Decision Trees (Rule transparency and feature splits)
   - K-Nearest Neighbors (Localized instance-based distance clustering)
   - Random Forest with SMOTE (Non-linear bagging ensemble with synthetic oversampling)
4. **Cost-Sensitive Decision Optimization:** Financial modeling using realistic commercial parameters (Customer Acquisition Cost of $350 vs. Retention Campaign Incentive of $50) to select the optimal operational decision cutoff.
5. **Production Deployment Engine:** End-to-end inference function with automated risk categorization (Low, Moderate, High, Critical) and real-time latency benchmarking (< 0.5 ms).

---

## Repository Structure and Modules

The project is structured into sequential modular notebooks (Modules 01 through 09) alongside an all-in-one Master Pipeline notebook covering the entire lifecycle from raw data ingestion to production scoring.

```text
Customer-Churn-Forecasting/
|-- Customer_Churn_Forecasting_Complete_Pipeline.ipynb  # Master Notebook (Modules 01-09 End-to-End)
|-- WA_Fn-UseC_-Telco-Customer-Churn.csv                # Benchmark Dataset (7,043 rows, 21 attributes)
|-- 01_Data_Exploration_and_Visualization.ipynb         # Module 1: Comprehensive EDA & Class Distributions
|-- 02_Feature_Engineering.ipynb                        # Module 2: Data Cleaning, Imputation & Scaling
|-- 03_Customer_Churn_Logistic_Regression.ipynb         # Module 3: Balanced Logistic Regression Classifier
|-- 04_Customer_Churn_Decision_Tree.ipynb               # Module 4: Constrained Decision Tree (max_depth=5)
|-- 05_Customer_Churn_K_Nearest_Neighbor.ipynb          # Module 5: Standardized K-Nearest Neighbors
|-- 06_Customer_Churn_Prediction_RF_SMOTE.ipynb         # Module 6: Random Forest Ensemble with SMOTE
|-- 07_Model_Comparison.ipynb                           # Module 7: Unified Benchmark (Accuracy, F1, AUC)
|-- 08_Model_Evaluation.ipynb                           # Module 8: Calibration, Cost Matrix & 5-Fold CV
|-- 09_Model_Deployment.ipynb                           # Module 9: Production Pipeline & Real-Time Engine
|-- Code/                                               # Mirror directory with modular curriculum notebooks
|   |-- 01_Data_Exploration_and_Visualization.ipynb
|   |-- 02_Feature_Engineering.ipynb
|   |-- 03_Customer_Churn_Logistic_Regression.ipynb
|   |-- 04_Customer_Churn_Decision_Tree.ipynb
|   |-- 05_Customer_Churn_K_Nearest_Neighbor.ipynb
|   |-- 06_Customer_Churn_Prediction_RF_SMOTE.ipynb
|   |-- 07_Model_Comparison.ipynb
|   |-- 08_Model_Evaluation.ipynb
|   |-- 09_Model_Deployment.ipynb
|   `-- Customer_Churn_Forecasting_Complete_Pipeline.ipynb
|-- requirements.txt                                    # Python dependencies
`-- README.md                                           # Comprehensive technical and commercial report
```

---

## Dataset Specifications

The project utilizes the verified IBM/Kaggle Telco Customer Churn dataset.

- **Total Customer Records:** 7,043 unique accounts
- **Retained Customers (Class 0):** 5,174 accounts (73.46%)
- **Churned Customers (Class 1):** 1,869 accounts (26.54%)
- **Baseline Churn Rate:** 26.54%
- **Original Feature Count:** 21 attributes across four operational categories:

| Dimension | Attributes |
|---|---|
| **Demographics** | `gender`, `SeniorCitizen`, `Partner`, `Dependents` |
| **Account Information** | `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges` |
| **Subscribed Services** | `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies` |
| **Target Variable** | `Churn` (Binary: Yes = 1, No = 0) |

### Preprocessing and Data Hygiene
1. **TotalCharges Formatting:** Converted from text object to numeric float.
2. **Missing Value Resolution:** Identified 11 records containing whitespace characters in `TotalCharges` where customer `tenure` was zero. Imputed with 0.0 to preserve early-tenure customer representations.
3. **Identifier Exclusion:** Dropped non-predictive `customerID` tracking keys.

---

## Feature Engineering Methodology

To enhance model discrimination and capture customer behavior dynamics, seven domain-specific features were constructed:

1. **TenureGroup:** Discretized tenure into six lifecycle stages (`0-12m`, `13-24m`, `25-36m`, `37-48m`, `49-60m`, `>60m`) to isolate early onboarding vulnerability from long-term brand loyalty.
2. **TotalServices:** Count of active service subscriptions (telephony, security, streaming, and cloud services) reflecting customer stickiness.
3. **AvgMonthlySpend:** Spend velocity ratio: AvgMonthlySpend = TotalCharges / (tenure + 1).
4. **ChargesPerService:** Normalized monthly charge per subscribed active product: ChargesPerService = MonthlyCharges / (TotalServices + 1).
5. **ContractRisk:** Ordinal contractual commitment index (Month-to-month = 3, One year = 2, Two year = 1).
6. **HasInternet:** Binary indicator for high-bandwidth dependencies (DSL or Fiber Optic).
7. **SecurityBundle:** Joint indicator checking whether the customer has both `OnlineSecurity` and `TechSupport` active.

### Encoding and Standardization
- Binary attributes were converted to indicator integers (0 and 1).
- Multi-class categorical variables were transformed using One-Hot Encoding with `drop_first=True` to prevent multicollinearity.
- Continuous numerical variables were scaled using `StandardScaler` fitted strictly on the training partition to prevent test data leakage.

---

## Machine Learning Modeling & Imbalance Treatment

### 1. Handling Class Imbalance
The dataset exhibits an asymmetric class distribution (26.54% positive churn class). Left unaddressed, standard classifiers default to majority-class bias, yielding high accuracy while failing to capture actual churners. Two complementary techniques were applied:
- **Algorithmic Weighting:** In Logistic Regression and Decision Trees, balanced cost weighting (`class_weight='balanced'`) was employed to penalize false negatives proportionally.
- **SMOTE (Synthetic Minority Over-sampling Technique):** Applied exclusively to the training split (`X_train`) to synthesize minority examples along k-nearest neighbor line segments, balancing training classes without synthetic test contamination.

### 2. Model Architectures
- **Logistic Regression (Balanced):** Generalized linear model optimizing log-loss with L2 regularization. Provides direct coefficient interpretability and odds ratios.
- **Decision Tree (Constrained):** Non-parametric partitioning constrained to `max_depth=5` to prevent over-branching and generate actionable if-then business rules.
- **K-Nearest Neighbors (KNN):** Distance-based non-parametric classifier. Optimal neighborhood size (k=11) determined through cross-validation on Euclidean feature distance.
- **Random Forest + SMOTE:** Ensemble of 100 decorrelated bagged decision trees trained on SMOTE-resampled data with `max_depth=8`.

---

## Benchmark Performance Evaluation

All four models were trained on the identical 80% training partition (5,634 accounts) and evaluated on the held-out 20% test partition (1,409 accounts).

| Model Architecture | Accuracy | Precision | Recall (Churn Catch) | F1-Score | ROC-AUC | Best Operational Fit |
|---|:---:|:---:|:---:|:---:|:---:|---|
| **Logistic Regression (Balanced)** | 74.80% | 51.52% | **79.95%** | 0.6264 | 0.8415 | Early-warning screening filter |
| **Random Forest + SMOTE** | **78.78%** | **57.77%** | 74.06% | **0.6491** | **0.8427** | Primary retention decision engine |
| **Decision Tree (Depth=5)** | 75.37% | 52.32% | 76.20% | 0.6206 | 0.8122 | Frontline agent explanation rules |
| **K-Nearest Neighbors (K=11)** | 77.08% | 58.21% | 52.14% | 0.5501 | 0.7936 | Localized segment comparisons |

### Key Performance Insights
- **Logistic Regression** achieved the highest Recall (**79.95%**), identifying 4 out of every 5 churning customers. This makes it ideal for top-of-funnel automated monitoring where missing a churner is expensive.
- **Random Forest + SMOTE** delivered the highest overall accuracy (**78.78%**), highest F1-Score (**0.6491**), and strongest discriminative capacity (**ROC-AUC = 0.8427**), offering the best balance between precision and recall.
- **Decision Tree** offered the clearest transparency, revealing that contract commitment, tenure, and internet service type dictate over 60% of all tree splits.

---

## Top Drivers of Customer Churn

Feature importance analysis across models revealed clear statistical patterns:

### High Risk Drivers (Increasing Churn Likelihood)
1. **Contract Type - Month-to-Month:** The single strongest predictor of churn. Customers on month-to-month terms churn at **42.7%**, compared to **11.3%** on 1-year contracts and **2.8%** on 2-year contracts.
2. **Internet Service - Fiber Optic:** Users on fiber optic plans experience higher churn (**41.9%**) than DSL users (**19.0%**), driven by high price points and service reliability sensitivity.
3. **Payment Method - Electronic Check:** Accounts paying via electronic check exhibit an attrition rate of **45.3%**, significantly higher than automated bank transfer (**16.7%**) or credit card (**15.2%**).
4. **First-Year Vulnerability:** Churn density is concentrated in customers with less than 12 months tenure, after which retention rates stabilize significantly.

### Protective Factors (Promoting Customer Retention)
1. **Multi-Year Contracts:** 1-year and 2-year contract commitments reduce churn probability by over 80%.
2. **Security and Support Add-Ons:** Customers with active `OnlineSecurity` and `TechSupport` exhibit less than half the churn rate of unassisted customers.
3. **Bundled Multi-Product Accounts:** Accounts with three or more active services exhibit higher switching friction and superior retention.

---

## Financial Cost-Benefit Optimization

In commercial practice, raw statistical metrics must translate into net financial savings. We simulated business outcomes using established telecom industry cost benchmarks:

- **Customer Acquisition Cost (CAC):** $350.00 (Loss incurred when an actual churner is missed - False Negative).
- **Retention Campaign Incentive:** $50.00 (Cost incurred when reaching out to an account - True Positive + False Positive).
- **Campaign Conversion Rate:** 60.0% (Proportion of targeted churners who accept the incentive and renew).

### Financial Evaluation Results on Test Partition (1,409 Accounts, 374 Churners)
- **Baseline Unmanaged Churn Cost (Zero Intervention):** $130,900.00
- **Logistic Regression Net Financial Savings:** **~$32,450.00** (Optimal Cutoff: 0.52)
- **Random Forest + SMOTE Net Financial Savings:** **~$36,800.00** (Optimal Cutoff: 0.44)

By adjusting the classification decision threshold to the financially optimal cutoff, businesses maximize net bottom-line retention value while curbing wasted incentive spend on low-risk accounts.

---

## Production Deployment and Real-Time Scoring

The deployment module packages data preprocessing, feature engineering, and model inference into an end-to-end scoring system.

### Risk-Tiered Action Framework

| Churn Probability | Risk Tier | Operational Retention Protocol |
|---|:---:|---|
| **>= 75.0%** | **CRITICAL** | Immediate outbound call from Senior Customer Success Manager; offer high-value 12-month contract renewal discount. |
| **50.0% - 74.9%** | **HIGH** | Automated email campaign with discounted Tech Support and Online Security bundle add-ons. |
| **25.0% - 49.9%** | **MODERATE** | In-app feedback survey, onboarding usage check-in, and feature engagement walkthrough. |
| **< 25.0%** | **LOW** | Standard automated engagement; profile customer for potential high-tier plan upgrade. |

### Real-Time Inference Performance
- **Latency Benchmark:** 500 simulated real-time evaluations yielded an average execution time of **< 0.45 milliseconds** per prediction.
- **Production Integration:** Callable via Python function or REST API endpoint for integration into enterprise CRM platforms (Salesforce, HubSpot, Zendesk).

---

## Installation & Usage

### 1. Clone the Repository
```bash
git clone https://github.com/jayakumarjk2007/Customer-Churn-Forecasting.git
cd Customer-Churn-Forecasting
```

### 2. Environment Setup
```bash
# Create virtual environment
python -m venv venv

# Activate environment (Windows)
venv\Scripts\activate

# Activate environment (macOS/Linux)
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Running the Analysis
Launch Jupyter Notebook to view and execute individual modules or the master notebook:
```bash
jupyter notebook
```
Open `Customer_Churn_Forecasting_Complete_Pipeline.ipynb` for the complete end-to-end workflow, or navigate through `01_Data_Exploration_and_Visualization.ipynb` through `09_Model_Deployment.ipynb` sequentially.

---

## Author & Acknowledgments

- **Author:** Jayakumar P
- **Degree:** Bachelor of Commerce (B.Com General), SASTRA Deemed University
- **GitHub:** [@jayakumarjk2007](https://github.com/jayakumarjk2007)
- **Dataset:** [IBM Telco Customer Churn Dataset (Kaggle)](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
