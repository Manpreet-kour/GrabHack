# Project Nova — Equitable Credit Scoring Engine

## Overview
Project Nova is a comprehensive machine learning project that builds an alternative credit scoring model for gig-economy partners using synthetic data, with comprehensive fairness analysis and mitigation strategies.

## Project Objectives
- Build a credit scoring model for gig-economy partners
- Generate synthetic dataset with realistic features
- Implement fairness-aware machine learning
- Provide explainable AI insights using SHAP
- Demonstrate fairness mitigation techniques

## Dataset Features
The synthetic dataset includes 20,000 gig-economy partners with the following features:

### Financial Features
- `earnings_per_week`: Weekly earnings (200-1000, mean ~500)
- `refund_rate`: Rate of refunds (0-0.2)

### Operational Features
- `avg_daily_trips`: Average daily trips (2-20)
- `trip_variance`: Variance in trip patterns (0-15)
- `cancellation_rate`: Rate of trip cancellations (0-0.5)
- `acceptance_rate`: Rate of trip acceptances (0.5-1)
- `tenure_days`: Days as a partner (30-1500)

### Quality Features
- `avg_rating`: Average customer rating (3-5)

### Demographic Features
- `location_zone`: Urban, Suburban, or Rural
- `age_group`: Young, Middle-aged, or Senior
- `gender`: Male or Female

### Target Variable
- `creditworthy`: Binary classification (1=Good, 0=Bad)

## Files Included

### 1. `Project_Nova_Complete.py`
- Complete Python script with all functionality
- Organized into 17 logical sections (cells)
- Can be run as a standalone script or converted to notebook

### 2. `Project_Nova_Notebook.md`
- Markdown version with code blocks
- Easy to copy-paste into Google Colab
- Includes all explanations and markdown content

### 3. `README.md` (this file)
- Comprehensive project documentation
- Setup and usage instructions

## How to Use in Google Colab

### Option 1: Copy from Python Script
1. **Open Google Colab** and create a new notebook
2. **Copy each section** from `Project_Nova_Complete.py` (between `===` lines) into separate cells
3. **Run the first cell** to install required packages
4. **Run all cells sequentially** to complete the project

### Option 2: Import from Markdown
1. **Upload** `Project_Nova_Notebook.md` to Google Colab
2. **Convert to notebook**: File → Import notebook → Upload the markdown file
3. **Install packages** by running the first code cell
4. **Run all cells** using Runtime → Run all

## Required Packages
The notebook automatically installs these packages:
```bash
pandas numpy matplotlib seaborn scikit-learn shap fairlearn xgboost
```

## Project Workflow

### 1. Data Generation
- Creates synthetic dataset with 20,000 rows
- Implements realistic business rules for target variable
- Saves dataset as `nova_dataset.csv`

### 2. Exploratory Data Analysis (EDA)
- Dataset preview and basic statistics
- Distribution visualizations for all features
- Correlation analysis and heatmaps

### 3. Data Preprocessing
- One-hot encoding of categorical variables
- Train-test split (80-20) with stratification
- Feature scaling using StandardScaler

### 4. Model Training
- **Logistic Regression**: Baseline model
- **XGBoost**: Main model with hyperparameter tuning
- Performance comparison with ROC curves

### 5. Explainability (SHAP)
- Feature importance analysis
- SHAP summary plots
- Interpretable model decisions

### 6. Fairness Analysis
- Uses Fairlearn's MetricFrame
- Analyzes accuracy and selection rate by gender
- Calculates demographic disparities

### 7. Fairness Mitigation
- Applies ExponentiatedGradient with DemographicParity constraint
- Compares fairness metrics before vs after
- Visualizes improvement in disparities

### 8. Model Selection & Saving
- Selects best model based on performance and fairness
- Saves model as `nova_model.pkl`
- Includes scaler and metadata

## Expected Outputs

### Files Generated
- `nova_dataset.csv`: Synthetic dataset (20,000 rows × 13 columns)
- `nova_model.pkl`: Best performing model with metadata

### Visualizations
- Feature distribution plots
- Correlation heatmaps
- ROC curves comparison
- SHAP feature importance plots
- Fairness metrics by demographic groups
- Before/after mitigation comparisons

### Performance Metrics
- Accuracy and ROC AUC for all models
- Classification reports with precision/recall
- Fairness disparities (accuracy and selection rate)
- Mitigation effectiveness assessment

## Key Features

✅ **Complete workflow** from data generation to model deployment  
✅ **Fairness-aware ML** with Fairlearn integration  
✅ **Explainable AI** using SHAP analysis  
✅ **Multiple models** for comparison (Logistic Regression, XGBoost, Fair XGBoost)  
✅ **Google Colab ready** with proper package installation  
✅ **No manual edits required** - runs end-to-end  
✅ **Professional documentation** with comprehensive explanations  
✅ **Realistic synthetic data** following gig-economy patterns  
✅ **Business rule-based target** generation  

## Technical Implementation Details

### Fairness Analysis
- **Sensitive Feature**: `gender_Female` (binary)
- **Metrics**: Accuracy and Selection Rate
- **Disparity Calculation**: Max - Min across groups
- **Framework**: Fairlearn MetricFrame

### Fairness Mitigation
- **Algorithm**: ExponentiatedGradient
- **Constraint**: DemographicParity
- **Base Estimator**: XGBoost
- **Iterations**: 10 (configurable)

### Model Architecture
- **XGBoost Parameters**:
  - n_estimators: 100
  - max_depth: 6
  - learning_rate: 0.1
  - subsample: 0.8
  - colsample_bytree: 0.8

## Business Logic for Target Variable
A partner is considered creditworthy (1) if they meet ALL criteria:
- `earnings_per_week >= 400`
- `avg_rating >= 4.0`
- `cancellation_rate <= 0.3`
- `acceptance_rate >= 0.7`
- `refund_rate <= 0.1`

## Troubleshooting

### Common Issues
1. **Package Installation**: Ensure you run the pip install cell first
2. **Memory Issues**: Reduce dataset size by changing `n_samples` parameter
3. **Fairlearn Version**: Some versions may have API differences
4. **SHAP Warnings**: These are normal and can be ignored

### Performance Optimization
- Reduce `n_estimators` in XGBoost for faster training
- Decrease `max_iter` in ExponentiatedGradient
- Use smaller dataset for testing (e.g., 5,000 samples)

## Future Enhancements
- Additional fairness constraints (Equalized Odds, Equal Opportunity)
- Hyperparameter optimization for fairness-accuracy trade-off
- Cross-validation for more robust evaluation
- Additional demographic features and intersectional analysis
- Real-time fairness monitoring capabilities

## Citation
If you use this project in your research or work, please cite:
```
Project Nova: Equitable Credit Scoring Engine for Gig-Economy Partners
A comprehensive framework for fairness-aware machine learning in credit scoring
```

## License
This project is provided as-is for educational and research purposes.

---

## Quick Start Commands

```bash
# Clone or download the project files
# Open Google Colab
# Upload Project_Nova_Complete.py or Project_Nova_Notebook.md
# Follow the instructions above
```

**Happy Modeling! 🚀**
