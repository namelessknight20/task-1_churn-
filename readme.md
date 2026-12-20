# Intelligent Customer Churn Prediction & Business Decision Support System

End-to-end machine learning project built for the **DevTech IT Solution AIML Intern Ability Assessment**. The system predicts which telecom customers are likely to discontinue their service, explains the key factors driving churn, and provides an interactive Streamlit web interface for decision support.

---

## 1. Business Problem & Dataset

- **Objective:** Identify at-risk customers early so retention teams can take proactive action rather than reacting after cancellation.
- **Target Variable:** `Churn` (`1` = Churned / `Yes`, `0` = Stayed / `No`). A positive prediction (`1`) flags a customer as likely to discontinue service.
- **Dataset Source:** [IBM Telco Customer Churn Dataset](https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv) (publicly available sample dataset provided by IBM for educational and analytical use).
- **Dataset Dimensions:**
  - Raw: `7,043` rows × `21` columns
  - After cleaning & deduplication: `7,021` rows × `22` columns (`0` missing values)
- **Class Distribution:** `73.46%` Stayed (`5,174`) vs. `26.54%` Churned (`1,869`).

---

## 2. Project Structure

```text
devtech-churn-project/
├── app.py                   # Standalone Streamlit prediction interface
├── train_local.py           # Reproducible training script (saves model locally)
├── requirements.txt         # Python dependencies
├── models/
│   └── churn_model.joblib   # Saved sklearn Pipeline (preprocessor + RandomForest)
├── outputs/
│   └── eda/                 # Saved EDA and evaluation plots
└── README.md                # Project documentation
```

---

## 3. Data Cleaning & Feature Engineering

1. **Handled `TotalCharges`:** Converted text column to numeric using `pd.to_numeric(..., errors="coerce")`. Blank values belonged to brand-new customers (`tenure == 0`) and were filled with `0.0`.
2. **Dropped `customerID`:** Identifier column carrying no predictive customer behavior.
3. **Deduplication:** Removed `22` identical feature rows after dropping `customerID`.
4. **Standardized Categories:** Merged `"No internet service"` and `"No phone service"` into `"No"`, stripped whitespace, and mapped `SeniorCitizen` to readable `"Yes"` / `"No"` labels.
5. **Engineered Features:**
   - `num_services`: Total count of active subscribed services per customer (`0`–`8`).
   - `autopay`: Binary flag (`Yes`/`No`) indicating automatic bank transfer or credit card payment.
6. **Prevented Data Leakage:** Performed a **stratified 80/20 train/test split** *before* fitting `StandardScaler` or `OneHotEncoder` inside a `scikit-learn` `Pipeline` (`ColumnTransformer`).

---

## 4. Exploratory Data Analysis (5 Key Observations)

1. **Payment Method:** Customers paying by **Electronic check** churn at **~45%**, compared to **~17%** for automatic bank transfer, **~15%** for automatic credit card, and **~19%** for mailed check.
2. **Internet Service:** **Fiber optic** customers churn at **~42%**, more than double **DSL** customers (**~19%**), while customers with no internet service churn at **~7%**.
3. **Tech Support:** Customers **without** Tech Support churn at **~31%** vs. **~15%** for those with Tech Support.
4. **Tenure:** Churn spikes sharply during the **first 12 months** and decreases substantially for long-term customers. `tenure` has the strongest negative correlation with churn (**`-0.35`**).
5. **Monthly Charges & Collinearity:** Churned customers have a higher median monthly charge (**~$80 vs. ~$65**), and `MonthlyCharges` correlates positively with churn (**`+0.19`**). `TotalCharges` correlates strongly with `tenure` (`0.83`) and `MonthlyCharges` (`0.65`), while `num_services` correlates strongly with both (`0.80`).

---

## 5. Model Comparison & Evaluation

All three models were evaluated using **5-fold Stratified Cross-Validation** on the training set and tested on the held-out 20% test set (`1,405` customers). `class_weight="balanced"` was used for Logistic Regression and Random Forest to handle class imbalance.

| Model | CV ROC-AUC | Train ROC-AUC | Test ROC-AUC | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LogisticRegression** | 0.846 | 0.850 | 0.840 | 0.507 | 0.780 | 0.614 |
| **RandomForest (Selected)** | **0.848** | 0.894 | **0.843** | 0.537 | 0.769 | **0.632** |
| **GradientBoosting** | 0.847 | 0.882 | 0.838 | **0.653** | 0.511 | 0.573 |

### Why Random Forest Was Selected
- Achieved the highest **CV ROC-AUC (`0.848`)**, **Test ROC-AUC (`0.843`)**, and **F1-score (`0.632`)**.
- Accuracy (`0.76`) was **not** relied upon alone due to the 73.5% / 26.5% class imbalance.

### Confusion Matrix (Random Forest — Test Set)
- **True Negatives (`786`):** Correctly predicted Stay.
- **True Positives (`286`):** Correctly caught Churners.
- **False Positives (`247`):** Loyal customers flagged as churn risk (low cost: e.g., sending a retention email).
- **False Negatives (`86`):** Actual churners missed by the model (high cost: losing a customer without intervention).

### Feature Importance (Permutation Importance)
Measured by drop in Test ROC-AUC when each feature is randomly shuffled:
1. `Contract` (~`0.090`)
2. `InternetService` (~`0.050`)
3. `tenure` (~`0.030`)
4. `TotalCharges` (~`0.015`)
5. `MonthlyCharges`, `OnlineSecurity`, `PaymentMethod`, `TechSupport`

### Overfitting & Limitations
- `RandomForest` shows mild overfitting (`train_roc_auc = 0.894` vs. `test_roc_auc = 0.843`, gap of `0.051`), whereas `LogisticRegression` has minimal gap (`0.010`).
- The dataset is a static public telecom snapshot without real-time usage logs, customer support ticket history, or competitor pricing.

---

## 6. Business Insights & Recommendations

*(Note: All findings reflect historical correlation, **not proven causation**. Human review is required before offering discounts or retention incentives.)*

1. **Incentivize Longer Contracts:** Offer loyalty discounts or perks to move month-to-month customers onto 1-year or 2-year plans (`Contract` is the top predictor).
2. **Audit the Fiber Optic Experience:** Investigate pricing, service reliability, and competitor offers for Fiber optic customers (~42% churn).
3. **Strengthen First-Year Onboarding:** Add proactive check-ins and welcome perks during months 1–6 to reduce early-tenure churn.
4. **Bundle Support & Security Add-Ons:** Test discounted bundles pairing `TechSupport` and `OnlineSecurity` to increase customer stickiness.
5. **Encourage Autopay Adoption:** Offer a small one-time bill credit for Electronic check users (~45% churn) to switch to automatic bank/card payments.

---

## 7. Setup & Run Instructions

### 1. Clone or Download the Repository
```bash
git clone <your-repo-url>
cd devtech-churn-project
```

### 2. Create & Activate a Virtual Environment
**Windows (Command Prompt):**
```cmd
python -m venv churn_env
churn_env\Scripts\activate.bat
```
**macOS / Linux:**
```bash
python3 -m venv churn_env
source churn_env/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Train the Model Locally (if needed)
```bash
python train_local.py
```
This saves the trained pipeline to `models/churn_model.joblib`.

### 5. Launch the Streamlit Prediction App
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser.

---

## 8. Video Walkthrough

- **Mandatory Explanation Video:** `<Add your Google Drive or YouTube Unlisted link here>`

---

## 9. Acknowledgements & AI Disclosure

- **Dataset:** Public IBM Telco Customer Churn sample dataset.
- **Libraries:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib, Streamlit.
- **AI Assistance Disclosure:** AI tools (Gemini / Claude) were used for code structuring, debugging assistance, documentation drafting, and presentation organization. All pipeline steps, model choices, metrics, and business interpretations were reviewed and understood by the author.
