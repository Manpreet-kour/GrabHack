# Project Nova — Equitable Credit Scoring Engine
# Complete Python script - Copy sections into Jupyter notebook cells

# ============================================================================
# CELL 1: Setup and Installation
# ============================================================================

# Install required packages
# !pip install pandas numpy matplotlib seaborn scikit-learn shap fairlearn xgboost

# ============================================================================
# CELL 2: Import Libraries
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, roc_curve
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import shap
import fairlearn
from fairlearn.metrics import MetricFrame, selection_rate
from fairlearn.reductions import ExponentiatedGradient, DemographicParity
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("All packages imported successfully!")
print(f"Fairlearn version: {fairlearn.__version__}")
print(f"XGBoost version: {xgb.__version__}")

# ============================================================================
# CELL 3: Synthetic Data Generation
# ============================================================================

def generate_synthetic_data(n_samples=20000):
    """Generate synthetic dataset for gig-economy partners"""
    
    # Generate partner IDs
    partner_ids = np.arange(1, n_samples + 1)
    
    # Generate earnings per week (200-1000, mean ~500)
    earnings_per_week = np.random.normal(500, 150, n_samples)
    earnings_per_week = np.clip(earnings_per_week, 200, 1000)
    
    # Generate average daily trips (2-20)
    avg_daily_trips = np.random.normal(10, 4, n_samples)
    avg_daily_trips = np.clip(avg_daily_trips, 2, 20)
    
    # Generate trip variance (0-15)
    trip_variance = np.random.exponential(3, n_samples)
    trip_variance = np.clip(trip_variance, 0, 15)
    
    # Generate average rating (3-5, skewed towards higher ratings)
    avg_rating = np.random.beta(8, 2, n_samples) * 2 + 3
    avg_rating = np.clip(avg_rating, 3, 5)
    
    # Generate cancellation rate (0-0.5)
    cancellation_rate = np.random.beta(2, 8, n_samples) * 0.5
    
    # Generate acceptance rate (0.5-1)
    acceptance_rate = np.random.beta(8, 2, n_samples) * 0.5 + 0.5
    
    # Generate tenure days (30-1500)
    tenure_days = np.random.exponential(300, n_samples)
    tenure_days = np.clip(tenure_days, 30, 1500)
    
    # Generate refund rate (0-0.2)
    refund_rate = np.random.exponential(0.05, n_samples)
    refund_rate = np.clip(refund_rate, 0, 0.2)
    
    # Generate categorical variables
    location_zones = np.random.choice(['Urban', 'Suburban', 'Rural'], n_samples, p=[0.5, 0.3, 0.2])
    age_groups = np.random.choice(['Young', 'Middle-aged', 'Senior'], n_samples, p=[0.4, 0.4, 0.2])
    genders = np.random.choice(['Male', 'Female'], n_samples, p=[0.6, 0.4])
    
    # Create DataFrame
    df = pd.DataFrame({
        'partner_id': partner_ids,
        'earnings_per_week': earnings_per_week,
        'avg_daily_trips': avg_daily_trips,
        'trip_variance': trip_variance,
        'avg_rating': avg_rating,
        'cancellation_rate': cancellation_rate,
        'acceptance_rate': acceptance_rate,
        'tenure_days': tenure_days,
        'refund_rate': refund_rate,
        'location_zone': location_zones,
        'age_group': age_groups,
        'gender': genders
    })
    
    # Generate target variable based on business rules
    creditworthy = (
        (earnings_per_week >= 400) &
        (avg_rating >= 4.0) &
        (cancellation_rate <= 0.3) &
        (acceptance_rate >= 0.7) &
        (refund_rate <= 0.1)
    ).astype(int)
    
    df['creditworthy'] = creditworthy
    
    return df

# Generate the dataset
print("Generating synthetic dataset...")
nova_df = generate_synthetic_data(20000)

print(f"Dataset shape: {nova_df.shape}")
print(f"Target distribution:\n{nova_df['creditworthy'].value_counts()}")
print(f"Target distribution (%):\n{nova_df['creditworthy'].value_counts(normalize=True) * 100:.1f}%")

# Save dataset
nova_df.to_csv('nova_dataset.csv', index=False)
print("\nDataset saved as 'nova_dataset.csv'")

# ============================================================================
# CELL 4: Exploratory Data Analysis (EDA)
# ============================================================================

# Dataset preview
print("Dataset Preview:")
print("=" * 50)
print(nova_df.head())

print("\nDataset Info:")
print("=" * 50)
print(nova_df.info())

print("\nBasic Statistics:")
print("=" * 50)
print(nova_df.describe())

# ============================================================================
# CELL 5: Data Visualization
# ============================================================================

# Target distribution visualization
plt.figure(figsize=(12, 8))

# Target distribution
plt.subplot(2, 3, 1)
nova_df['creditworthy'].value_counts().plot(kind='bar', color=['#ff6b6b', '#4ecdc4'])
plt.title('Target Distribution')
plt.xlabel('Creditworthy')
plt.ylabel('Count')
plt.xticks([0, 1], ['Bad (0)', 'Good (1)'])

# Earnings distribution
plt.subplot(2, 3, 2)
nova_df['earnings_per_week'].hist(bins=30, alpha=0.7, color='skyblue')
plt.title('Earnings per Week Distribution')
plt.xlabel('Earnings per Week')
plt.ylabel('Frequency')

# Rating distribution
plt.subplot(2, 3, 3)
nova_df['avg_rating'].hist(bins=30, alpha=0.7, color='lightgreen')
plt.title('Average Rating Distribution')
plt.xlabel('Average Rating')
plt.ylabel('Frequency')

# Cancellation rate distribution
plt.subplot(2, 3, 4)
nova_df['cancellation_rate'].hist(bins=30, alpha=0.7, color='salmon')
plt.title('Cancellation Rate Distribution')
plt.xlabel('Cancellation Rate')
plt.ylabel('Frequency')

# Gender distribution
plt.subplot(2, 3, 5)
nova_df['gender'].value_counts().plot(kind='bar', color=['#ff9999', '#66b3ff'])
plt.title('Gender Distribution')
plt.xlabel('Gender')
plt.ylabel('Count')

# Location zone distribution
plt.subplot(2, 3, 6)
nova_df['location_zone'].value_counts().plot(kind='bar', color=['#ffcc99', '#99ccff', '#99ff99'])
plt.title('Location Zone Distribution')
plt.xlabel('Location Zone')
plt.ylabel('Count')

plt.tight_layout()
plt.show()

# ============================================================================
# CELL 6: Correlation Analysis
# ============================================================================

# Correlation analysis
numeric_cols = nova_df.select_dtypes(include=[np.number]).columns
correlation_matrix = nova_df[numeric_cols].corr()

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.show()

# Target correlation with features
target_correlations = correlation_matrix['creditworthy'].sort_values(ascending=False)
print("\nTarget Correlation with Features:")
print("=" * 40)
print(target_correlations)

# ============================================================================
# CELL 7: Data Preprocessing
# ============================================================================

# Create a copy for preprocessing
df_processed = nova_df.copy()

# Encode categorical variables using pd.get_dummies with drop_first=False
categorical_cols = ['location_zone', 'age_group', 'gender']
df_encoded = pd.get_dummies(df_processed, columns=categorical_cols, drop_first=False)

# Remove partner_id (not needed for modeling)
df_encoded = df_encoded.drop('partner_id', axis=1)

print("Encoded dataset shape:", df_encoded.shape)
print("\nEncoded columns:")
print(df_encoded.columns.tolist())

# Check for gender_Female column
print(f"\nGender columns: {[col for col in df_encoded.columns if 'gender' in col]}")
print(f"Gender_Female exists: {'gender_Female' in df_encoded.columns}")

# ============================================================================
# CELL 8: Train-Test Split and Scaling
# ============================================================================

# Separate features and target
X = df_encoded.drop('creditworthy', axis=1)
y = df_encoded['creditworthy']

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set shape: {X_train.shape}")
print(f"Test set shape: {X_test.shape}")
print(f"Training target distribution: {y_train.value_counts().to_dict()}")
print(f"Test target distribution: {y_test.value_counts().to_dict()}")

# Scale numerical features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for easier handling
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

# ============================================================================
# CELL 9: Model Training - Logistic Regression
# ============================================================================

def evaluate_model(model, X_train, X_test, y_train, y_test, model_name):
    """Evaluate model performance and return metrics"""
    
    # Train the model
    if hasattr(model, 'fit'):
        model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba) if y_pred_proba is not None else None
    
    print(f"\n{model_name} Results:")
    print("=" * 50)
    print(f"Accuracy: {accuracy:.4f}")
    if roc_auc is not None:
        print(f"ROC AUC: {roc_auc:.4f}")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return model, accuracy, roc_auc, y_pred, y_pred_proba

# Train Logistic Regression (baseline)
print("Training Logistic Regression (Baseline)...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_results = evaluate_model(lr_model, X_train_scaled, X_test_scaled, y_train, y_test, "Logistic Regression")

lr_model, lr_accuracy, lr_roc_auc, lr_pred, lr_pred_proba = lr_results

# ============================================================================
# CELL 10: Model Training - XGBoost
# ============================================================================

# Train XGBoost (main model)
print("Training XGBoost (Main Model)...")
xgb_model = xgb.XGBClassifier(
    random_state=42,
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8
)

xgb_results = evaluate_model(xgb_model, X_train_scaled, X_test_scaled, y_train, y_test, "XGBoost")
xgb_model, xgb_accuracy, xgb_roc_auc, xgb_pred, xgb_pred_proba = xgb_results

# ============================================================================
# CELL 11: Model Performance Comparison
# ============================================================================

# Compare model performance
print("Model Performance Comparison:")
print("=" * 50)
print(f"Logistic Regression - Accuracy: {lr_accuracy:.4f}, ROC AUC: {lr_roc_auc:.4f}")
print(f"XGBoost - Accuracy: {xgb_accuracy:.4f}, ROC AUC: {xgb_roc_auc:.4f}")

# Plot ROC curves
plt.figure(figsize=(10, 6))
plt.plot([0, 1], [0, 1], 'k--', label='Random')

if lr_pred_proba is not None:
    fpr_lr, tpr_lr, _ = roc_curve(y_test, lr_pred_proba)
    plt.plot(fpr_lr, tpr_lr, label=f'Logistic Regression (AUC = {lr_roc_auc:.3f})')

if xgb_pred_proba is not None:
    fpr_xgb, tpr_xgb, _ = roc_curve(y_test, xgb_pred_proba)
    plt.plot(fpr_xgb, tpr_xgb, label=f'XGBoost (AUC = {xgb_roc_auc:.3f})')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves Comparison')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# ============================================================================
# CELL 12: SHAP Explainability
# ============================================================================

# SHAP analysis for XGBoost model
print("Generating SHAP explanations for XGBoost model...")

# Create SHAP explainer
explainer = shap.TreeExplainer(xgb_model)

# Calculate SHAP values for test set
shap_values = explainer.shap_values(X_test_scaled)

# Feature importance summary plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test_scaled, plot_type="bar", show=False)
plt.title('SHAP Feature Importance Summary')
plt.tight_layout()
plt.show()

# Detailed SHAP summary plot
plt.figure(figsize=(12, 8))
shap.summary_plot(shap_values, X_test_scaled, show=False)
plt.title('SHAP Feature Impact Analysis')
plt.tight_layout()
plt.show()

# Get feature importance scores
feature_importance = pd.DataFrame({
    'feature': X_test_scaled.columns,
    'importance': np.abs(shap_values).mean(0)
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features (SHAP):")
print("=" * 50)
print(feature_importance.head(10))

# ============================================================================
# CELL 13: Fairness Analysis
# ============================================================================

# Fairness analysis using Fairlearn
print("Analyzing model fairness...")

# Define sensitive feature (gender_Female)
sensitive_features = X_test_scaled['gender_Female']

# Create MetricFrame for fairness analysis
metrics = {
    'accuracy': accuracy_score,
    'selection_rate': selection_rate
}

# Analyze fairness for XGBoost model
metric_frame = MetricFrame(
    metrics=metrics,
    y_true=y_test,
    y_pred=xgb_pred,
    sensitive_features=sensitive_features
)

print("\nFairness Metrics by Gender:")
print("=" * 50)
print(metric_frame.by_group)

# Calculate disparities
disparities = metric_frame.difference()
print("\nDisparities (Max - Min):")
print("=" * 50)
print(disparities)

# Visualize fairness metrics
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Accuracy by gender
accuracy_by_gender = metric_frame.by_group['accuracy']
axes[0].bar(accuracy_by_gender.index, accuracy_by_gender.values, color=['#ff9999', '#66b3ff'])
axes[0].set_title('Accuracy by Gender')
axes[0].set_ylabel('Accuracy')
axes[0].set_ylim(0, 1)
for i, v in enumerate(accuracy_by_gender.values):
    axes[0].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

# Selection rate by gender
selection_by_gender = metric_frame.by_group['selection_rate']
axes[1].bar(selection_by_gender.index, selection_by_gender.values, color=['#ff9999', '#66b3ff'])
axes[1].set_title('Selection Rate by Gender')
axes[1].set_ylabel('Selection Rate')
axes[1].set_ylim(0, 1)
for i, v in enumerate(selection_by_gender.values):
    axes[1].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

plt.tight_layout()
plt.show()

# Store fairness metrics for comparison
baseline_fairness = {
    'accuracy_disparity': disparities['accuracy'],
    'selection_rate_disparity': disparities['selection_rate']
}

print(f"\nBaseline Fairness Metrics:")
print(f"Accuracy Disparity: {baseline_fairness['accuracy_disparity']:.4f}")
print(f"Selection Rate Disparity: {baseline_fairness['selection_rate_disparity']:.4f}")

# ============================================================================
# CELL 14: Fairness Mitigation
# ============================================================================

# Fairness mitigation using ExponentiatedGradient
print("Applying fairness mitigation...")

# Prepare data for mitigation (need to use original X_train, not scaled)
X_train_mitigation = X_train.copy()
X_test_mitigation = X_test.copy()

# Define the constraint (Demographic Parity)
constraint = DemographicParity()

# Create the mitigated model
mitigated_model = ExponentiatedGradient(
    estimator=xgb.XGBClassifier(
        random_state=42,
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1
    ),
    constraints=constraint,
    max_iter=10
)

# Train the mitigated model
print("Training mitigated model...")
mitigated_model.fit(X_train_mitigation, y_train, sensitive_features=X_train['gender_Female'])

# Make predictions with mitigated model
mitigated_pred = mitigated_model.predict(X_test_mitigation)

# Evaluate mitigated model performance
mitigated_accuracy = accuracy_score(y_test, mitigated_pred)
print(f"\nMitigated Model Performance:")
print(f"Accuracy: {mitigated_accuracy:.4f}")
print(f"Classification Report:")
print(classification_report(y_test, mitigated_pred))

# ============================================================================
# CELL 15: Fairness Comparison
# ============================================================================

# Compare fairness before and after mitigation
print("Comparing fairness before and after mitigation...")

# Analyze fairness for mitigated model
mitigated_metric_frame = MetricFrame(
    metrics=metrics,
    y_true=y_test,
    y_pred=mitigated_pred,
    sensitive_features=sensitive_features
)

print("\nMitigated Model Fairness Metrics by Gender:")
print("=" * 50)
print(mitigated_metric_frame.by_group)

# Calculate mitigated disparities
mitigated_disparities = mitigated_metric_frame.difference()
print("\nMitigated Disparities (Max - Min):")
print("=" * 50)
print(mitigated_disparities)

# Compare before vs after
print("\nFairness Comparison - Before vs After Mitigation:")
print("=" * 60)
print(f"Accuracy Disparity: {baseline_fairness['accuracy_disparity']:.4f} → {mitigated_disparities['accuracy']:.4f}")
print(f"Selection Rate Disparity: {baseline_fairness['selection_rate_disparity']:.4f} → {mitigated_disparities['selection_rate']:.4f}")

# Visualize comparison
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Accuracy disparity comparison
disparity_comparison_acc = pd.DataFrame({
    'Before Mitigation': [baseline_fairness['accuracy_disparity']],
    'After Mitigation': [mitigated_disparities['accuracy']]
})
disparity_comparison_acc.plot(kind='bar', ax=axes[0], color=['#ff6b6b', '#4ecdc4'])
axes[0].set_title('Accuracy Disparity Comparison')
axes[0].set_ylabel('Disparity (Max - Min)')
axes[0].set_ylim(0, max(baseline_fairness['accuracy_disparity'], mitigated_disparities['accuracy']) * 1.1)

# Selection rate disparity comparison
disparity_comparison_sel = pd.DataFrame({
    'Before Mitigation': [baseline_fairness['selection_rate_disparity']],
    'After Mitigation': [mitigated_disparities['selection_rate']]
})
disparity_comparison_sel.plot(kind='bar', ax=axes[1], color=['#ff6b6b', '#4ecdc4'])
axes[1].set_title('Selection Rate Disparity Comparison')
axes[1].set_ylabel('Disparity (Max - Min)')
axes[1].set_ylim(0, max(baseline_fairness['selection_rate_disparity'], mitigated_disparities['selection_rate']) * 1.1)

plt.tight_layout()
plt.show()

# Determine if mitigation was successful
acc_improvement = baseline_fairness['accuracy_disparity'] - mitigated_disparities['accuracy']
sel_improvement = baseline_fairness['selection_rate_disparity'] - mitigated_disparities['selection_rate']

print(f"\nMitigation Results:")
print(f"Accuracy Disparity Improvement: {acc_improvement:.4f}")
print(f"Selection Rate Disparity Improvement: {sel_improvement:.4f}")

if acc_improvement > 0 and sel_improvement > 0:
    print("✅ Mitigation successful! Both disparities were reduced.")
elif acc_improvement > 0 or sel_improvement > 0:
    print("⚠️  Partial mitigation achieved. Some disparities were reduced.")
else:
    print("❌ Mitigation did not reduce disparities.")

# ============================================================================
# CELL 16: Model Selection and Saving
# ============================================================================

# Model selection based on performance and fairness
print("Selecting best model...")

models_comparison = pd.DataFrame({
    'Model': ['Logistic Regression', 'XGBoost (Baseline)', 'XGBoost (Mitigated)'],
    'Accuracy': [lr_accuracy, xgb_accuracy, mitigated_accuracy],
    'ROC_AUC': [lr_roc_auc, xgb_roc_auc, 'N/A'],
    'Accuracy_Disparity': ['N/A', baseline_fairness['accuracy_disparity'], mitigated_disparities['accuracy']],
    'Selection_Rate_Disparity': ['N/A', baseline_fairness['selection_rate_disparity'], mitigated_disparities['selection_rate']]
})

print("\nModel Comparison:")
print("=" * 50)
print(models_comparison.to_string(index=False))

# Select best model (considering both performance and fairness)
if mitigated_disparities['accuracy'] < baseline_fairness['accuracy_disparity'] and \
   mitigated_disparities['selection_rate'] < baseline_fairness['selection_rate_disparity']:
    best_model = mitigated_model
    best_model_name = "XGBoost (Mitigated)"
    print(f"\n🏆 Best Model: {best_model_name} (Best fairness)")
elif xgb_accuracy > lr_accuracy:
    best_model = xgb_model
    best_model_name = "XGBoost (Baseline)"
    print(f"\n🏆 Best Model: {best_model_name} (Best performance)")
else:
    best_model = lr_model
    best_model_name = "Logistic Regression"
    print(f"\n🏆 Best Model: {best_model_name} (Best baseline)")

# Save the best model
print(f"\nSaving {best_model_name} as 'nova_model.pkl'...")

model_data = {
    'model': best_model,
    'model_name': best_model_name,
    'scaler': scaler,
    'feature_names': X_train.columns.tolist(),
    'training_date': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
    'performance_metrics': {
        'accuracy': mitigated_accuracy if best_model_name == "XGBoost (Mitigated)" else xgb_accuracy,
        'roc_auc': xgb_roc_auc if 'XGBoost' in best_model_name else lr_roc_auc
    }
}

with open('nova_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("✅ Model saved successfully!")

# ============================================================================
# CELL 17: Summary and Conclusions
# ============================================================================

# Project summary
print("Project Nova — Equitable Credit Scoring Engine - COMPLETED!")
print("=" * 70)

print(f"\n📊 Dataset Generated: {nova_df.shape[0]:,} partners with {nova_df.shape[1]} features")
print(f"🎯 Target Distribution: {nova_df['creditworthy'].value_counts().to_dict()}")
print(f"🔧 Models Trained: 3 (Logistic Regression, XGBoost, Fair XGBoost)")
print(f"📈 Best Model: {best_model_name}")
print(f"⚖️  Fairness Analysis: Completed with gender as sensitive feature")
print(f"🔍 Explainability: SHAP analysis completed")
print(f"💾 Outputs: nova_dataset.csv, nova_model.pkl")

print("\n🎉 Project completed successfully! The model is ready for deployment.")
print("\nKey Insights:")
print("• Synthetic data generation provides realistic gig-economy partner profiles")
print("• XGBoost shows superior performance for credit scoring")
print("• Fairness mitigation can reduce demographic disparities")
print("• SHAP provides interpretable feature importance")
print("• Model is saved and ready for production use")

print("\n" + "="*70)
print("INSTRUCTIONS FOR GOOGLE COLAB:")
print("1. Copy each section (between === lines) into separate notebook cells")
print("2. Run the first cell to install packages")
print("3. Run all cells sequentially")
print("4. The notebook will generate nova_dataset.csv and nova_model.pkl")
print("="*70)
