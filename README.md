
# Bank Marketing Classification

## Project Overview
A Machine Learning-based Bank Marketing Campaign Success Prediction system using XGBoost and Streamlit.

This application predicts whether a customer is likely to subscribe to a bank term deposit based on customer information and previous campaign data.

## Dataset
- Dataset: UCI Bank Marketing Dataset
- Total Records: 45,211
- Input Features: 15
- Target: y (0 = No, 1 = Yes)
- Duration feature excluded to avoid data leakage.

## Machine Learning Algorithms
- Logistic Regression
- Random Forest
- XGBoost

**Selected Model:** XGBoost

## Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 81.50% |
| Precision | 34.24% |
| Recall | 63.14% |
| F1-Score | 44.40% |
| ROC-AUC | 80.43% |

## Technologies Used
- Python
- Pandas
- Scikit-learn
- XGBoost
- Streamlit
- Joblib

## Project Structure

```text
Bank-Marketing-Classification/
├── app.py
├── bank_preprocessor.pkl
├── bank_marketing_xgb.json
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/mostafaalhossain220/Bank-Marketing-Classification.git
```

### 2. Navigate to Project Folder

```bash
cd Bank-Marketing-Classification
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

## Application Features
- Customer information input form
- YES/NO subscription prediction
- Prediction probability display
- Single-page Streamlit interface
- XGBoost-based prediction

## Model Limitations
- Predictions are estimates, not guaranteed customer decisions.
- The dataset may not represent every bank or customer population.
- The target classes are imbalanced, so precision and recall should be considered alongside accuracy.

## Author

**Mostafa Al Hossain**

B.Sc. in Software Engineering  
Daffodil International University
