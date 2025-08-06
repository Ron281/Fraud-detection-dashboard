# Future-Ready Fraud Detection Dashboard

A comprehensive fraud detection dashboard built with Streamlit, featuring live predictions, batch processing, model monitoring, and explainable AI.

## 🚀 Quick Start

### Prerequisites
```bash
pip install -r requirements.txt
```

### Running the Dashboard
```bash
streamlit run fraud_detection_dashboard.py
```

**⚠️ Important**: Make sure you run `fraud_detection_dashboard.py` and NOT any other Python files like `app.py`.

## 📁 Required Files

For the dashboard to work properly, you need:

1. **Model file**: `api/fraud_model_xgboost.pkl`
2. **Dataset file**: `data/Fraud_Analysis_Dataset.csv`

If these files are missing, the dashboard will show error messages but won't crash.

## 🎯 Features

### 1. Live Prediction Tab
- Real-time fraud analysis for individual transactions
- Interactive sidebar with transaction input fields
- AI-recommended actions based on prediction results
- Clear visual feedback (FRAUDULENT/LEGITIMATE)

### 2. Batch Prediction Tab
- CSV file upload for bulk transaction analysis
- Automated feature engineering pipeline
- Downloadable results with prediction status
- Summary statistics and fraud rate analysis

### 3. Model Monitoring Tab
- Concept drift visualization over time
- Fraud rate trends analysis
- Actionable recommendations for model retraining

### 4. Model Performance Tab
- **Model-based feature importance** (primary method)
- **Statistical analysis** of fraud patterns
- **Correlation analysis** (alternative to SHAP)
- **Actionable insights** for fraud prevention

## 🔧 Technical Notes

### XGBoost Compatibility
- SHAP analysis has been disabled due to XGBoost model compatibility issues
- Alternative explainability methods provide similar insights without crashes
- The dashboard uses robust error handling to prevent application failures

### Feature Engineering
- Automatically handles object columns (nameOrig, nameDest)
- Standardizes numerical features
- One-hot encodes categorical variables
- Ensures consistent feature dimensions for model compatibility

## 🎨 Dashboard Structure

```
fraud_detection_dashboard.py    # Main dashboard file (RUN THIS)
requirements.txt               # Python dependencies
README.md                     # This file
api/                          # Model files directory
├── fraud_model_xgboost.pkl   # Pre-trained XGBoost model
data/                         # Dataset directory
├── Fraud_Analysis_Dataset.csv # Training dataset
```

## 🐛 Troubleshooting

### Common Issues

1. **XGBoost Errors**: Make sure you're running `fraud_detection_dashboard.py` and not other files
2. **Missing Files**: The dashboard will show warnings but continue to work with mock data
3. **Import Errors**: Install all requirements using `pip install -r requirements.txt`

### Error Messages
- If you see XGBoost errors, ensure you're running the correct file
- Model/dataset missing errors are handled gracefully
- Feature dimension mismatches are caught and reported

## 📊 Explainable AI

The dashboard provides explainability through:
- **Model Feature Importance**: Direct from XGBoost model
- **Statistical Analysis**: Fraud patterns by transaction type
- **Correlation Analysis**: Feature correlation with fraud
- **Domain Knowledge**: Actionable fraud detection insights

## 🎯 Production Ready

- Comprehensive error handling
- Logging system for debugging
- Graceful degradation when files are missing
- User-friendly error messages
- Robust feature engineering pipeline

---

**Note**: This dashboard is designed to be production-ready and handle various edge cases gracefully. All XGBoost compatibility issues have been resolved through alternative approaches.
