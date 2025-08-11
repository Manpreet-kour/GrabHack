import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import io
import base64
from datetime import datetime
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, precision_score, recall_score, f1_score, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

# Import fairlearn modules
try:
    import fairlearn.metrics as fl_metrics
    import fairlearn.reductions as fl_reductions
except ImportError:
    fl_metrics = None
    fl_reductions = None

# Page configuration
st.set_page_config(
    page_title="Project Nova - Equitable Credit Scoring Engine",
    page_icon="🚀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .section-header {
        font-size: 2rem;
        font-weight: bold;
        color: #2c3e50;
        margin-top: 2rem;
        margin-bottom: 1rem;
        border-bottom: 3px solid #3498db;
        padding-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #3498db;
        margin: 0.5rem 0;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #c3e6cb;
    }
    .info-message {
        background-color: #d1ecf1;
        color: #0c5460;
        padding: 1rem;
        border-radius: 0.5rem;
        border: 1px solid #bee5eb;
    }
</style>
""", unsafe_allow_html=True)

# Main header
st.markdown('<h1 class="main-header">🚀 Project Nova — Equitable Credit Scoring Engine</h1>', unsafe_allow_html=True)
st.markdown("### Building Fair and Transparent Credit Scoring for the Gig Economy")

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.selectbox(
    "Choose a section:",
    ["🏠 Home", "📊 Data Generation", "🔍 Exploratory Data Analysis", 
     "🤖 Model Training", "📈 Model Performance", "⚖️ Fairness Analysis", 
     "🛠️ Fairness Mitigation", "💾 Model Management"]
)

# Initialize session state
if 'data_generated' not in st.session_state:
    st.session_state.data_generated = False
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False
if 'fairness_analyzed' not in st.session_state:
    st.session_state.fairness_analyzed = False

# Utility functions
def generate_synthetic_data(n_samples=20000):
    """Generate synthetic dataset for Project Nova"""
    np.random.seed(42)
    
    # Generate features
    partner_id = np.arange(1, n_samples + 1)
    earnings_per_week = np.random.normal(500, 150, n_samples)
    earnings_per_week = np.clip(earnings_per_week, 200, 1000)
    
    avg_daily_trips = np.random.poisson(8, n_samples)
    avg_daily_trips = np.clip(avg_daily_trips, 2, 20)
    
    trip_variance = np.random.exponential(5, n_samples)
    trip_variance = np.clip(trip_variance, 0, 15)
    
    avg_rating = np.random.normal(4.2, 0.6, n_samples)
    avg_rating = np.clip(avg_rating, 3.0, 5.0)
    
    cancellation_rate = np.random.beta(2, 8, n_samples)
    cancellation_rate = np.clip(cancellation_rate, 0, 0.5)
    
    acceptance_rate = np.random.beta(8, 2, n_samples)
    acceptance_rate = np.clip(acceptance_rate, 0.5, 1.0)
    
    tenure_days = np.random.exponential(300, n_samples)
    tenure_days = np.clip(tenure_days, 30, 1500).astype(int)
    
    refund_rate = np.random.exponential(0.05, n_samples)
    refund_rate = np.clip(refund_rate, 0, 0.2)
    
    location_zones = np.random.choice(["Urban", "Suburban", "Rural"], n_samples, p=[0.5, 0.3, 0.2])
    age_groups = np.random.choice(["Young", "Middle-aged", "Senior"], n_samples, p=[0.4, 0.4, 0.2])
    gender = np.random.choice(["Male", "Female"], n_samples, p=[0.6, 0.4])
    
    # Target variable based on business rules
    creditworthy = (
        (earnings_per_week >= 400) &
        (avg_rating >= 4.0) &
        (cancellation_rate <= 0.3) &
        (acceptance_rate >= 0.7) &
        (refund_rate <= 0.1)
    ).astype(int)
    
    # Create DataFrame
    df = pd.DataFrame({
        'partner_id': partner_id,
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
        'gender': gender,
        'creditworthy': creditworthy
    })
    
    return df

def get_download_link(df, filename, text):
    """Generate a download link for a DataFrame"""
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">{text}</a>'
    return href

# Page routing
if page == "🏠 Home":
    st.markdown('<h2 class="section-header">Welcome to Project Nova</h2>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("""
        **Project Nova** is an innovative credit scoring engine designed specifically for gig economy partners. 
        Our mission is to provide fair, transparent, and accurate credit assessments while ensuring 
        algorithmic fairness and mitigating bias.
        
        ### 🎯 Key Objectives
        - **Alternative Credit Scoring**: Develop creditworthiness models for gig workers
        - **Fairness Analysis**: Identify and measure potential biases in our models
        - **Bias Mitigation**: Implement techniques to reduce unfair discrimination
        - **Transparency**: Provide explainable AI insights for better decision-making
        
        ### 🚀 Getting Started
        1. **Generate Data**: Create synthetic dataset for analysis
        2. **Explore Data**: Understand patterns and distributions
        3. **Train Models**: Build and evaluate credit scoring models
        4. **Analyze Fairness**: Assess model fairness across demographic groups
        5. **Mitigate Bias**: Apply fairness constraints and measure improvements
        
        ### 📊 Dataset Features
        - **Financial Metrics**: Earnings, trip patterns, ratings
        - **Behavioral Metrics**: Cancellation rates, acceptance rates, refund rates
        - **Demographic Features**: Age groups, gender, location zones
        - **Target Variable**: Creditworthiness (Good/Bad)
        """)
    
    with col2:
        st.markdown("### 📈 Project Status")
        status_col1, status_col2 = st.columns(2)
        
        with status_col1:
            if st.session_state.data_generated:
                st.success("✅ Data Generated")
            else:
                st.info("⏳ Data Pending")
        
        with status_col2:
            if st.session_state.models_trained:
                st.success("✅ Models Trained")
            else:
                st.info("⏳ Models Pending")
        
        st.markdown("### 🔧 Technical Stack")
        st.markdown("""
        - **Data Processing**: Pandas, NumPy
        - **Machine Learning**: Scikit-learn, XGBoost
        - **Fairness**: Fairlearn
        - **Visualization**: Matplotlib, Seaborn
        - **Explainability**: SHAP
        """)
        
        st.markdown("### 📚 Documentation")
        st.markdown("""
        - [Project README](README.md)
        - [Complete Python Script](Project_Nova_Complete.py)
        - [Notebook Version](Project_Nova_Notebook.md)
        """)

elif page == "📊 Data Generation":
    st.markdown('<h2 class="section-header">Data Generation</h2>', unsafe_allow_html=True)
    
    st.markdown("""
    Generate synthetic data for Project Nova. This dataset simulates real-world gig economy partner data
    with realistic distributions and relationships between features.
    """)
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown("### 🎲 Data Parameters")
        n_samples = st.slider("Number of samples:", min_value=1000, max_value=50000, value=20000, step=1000)
        
        if st.button("🚀 Generate Synthetic Data", type="primary"):
            with st.spinner("Generating synthetic dataset..."):
                df = generate_synthetic_data(n_samples)
                st.session_state.df = df
                st.session_state.data_generated = True
                st.success(f"✅ Successfully generated {n_samples:,} synthetic records!")
        
        if 'df' in st.session_state:
            st.markdown("### 📊 Dataset Overview")
            st.dataframe(st.session_state.df.head(10))
            
            col_stats1, col_stats2 = st.columns(2)
            
            with col_stats1:
                st.markdown("**Dataset Shape:**")
                st.info(f"Rows: {st.session_state.df.shape[0]:,}")
                st.info(f"Columns: {st.session_state.df.shape[1]}")
            
            with col_stats2:
                st.markdown("**Target Distribution:**")
                target_counts = st.session_state.df['creditworthy'].value_counts()
                st.info(f"Good Credit: {target_counts[1]:,} ({target_counts[1]/len(st.session_state.df)*100:.1f}%)")
                st.info(f"Bad Credit: {target_counts[0]:,} ({target_counts[0]/len(st.session_state.df)*100:.1f}%)")
            
            # Download button
            st.markdown("### 💾 Download Dataset")
            st.markdown(get_download_link(st.session_state.df, "nova_dataset.csv", "📥 Download CSV"), unsafe_allow_html=True)
    
    with col2:
        st.markdown("### 📋 Feature Description")
        st.markdown("""
        **Financial Metrics:**
        - `earnings_per_week`: Weekly earnings ($200-$1000)
        - `avg_daily_trips`: Average daily trip count (2-20)
        - `trip_variance`: Variability in trip patterns (0-15)
        
        **Performance Metrics:**
        - `avg_rating`: Average customer rating (3.0-5.0)
        - `cancellation_rate`: Rate of cancelled trips (0-0.5)
        - `acceptance_rate`: Rate of accepted trip requests (0.5-1.0)
        - `refund_rate`: Rate of refunds issued (0-0.2)
        
        **Demographic Features:**
        - `tenure_days`: Days since joining platform (30-1500)
        - `location_zone`: Urban/Suburban/Rural
        - `age_group`: Young/Middle-aged/Senior
        - `gender`: Male/Female
        
        **Target Variable:**
        - `creditworthy`: Binary classification (1=Good, 0=Bad)
        """)
        
        st.markdown("### 🎯 Business Rules")
        st.markdown("""
        A partner is considered **creditworthy** if they meet ALL criteria:
        - Earnings ≥ $400/week
        - Rating ≥ 4.0
        - Cancellation rate ≤ 30%
        - Acceptance rate ≥ 70%
        - Refund rate ≤ 10%
        """)

elif page == "🔍 Exploratory Data Analysis":
    st.markdown('<h2 class="section-header">Exploratory Data Analysis</h2>', unsafe_allow_html=True)
    
    if 'df' not in st.session_state:
        st.warning("⚠️ Please generate data first in the Data Generation section.")
        st.stop()
    
    df = st.session_state.df
    
    st.markdown("### 📊 Dataset Preview")
    st.dataframe(df.head(10))
    
    # Basic statistics
    st.markdown("### 📈 Descriptive Statistics")
    st.dataframe(df.describe())
    
    # Target distribution
    st.markdown("### 🎯 Target Variable Analysis")
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(8, 6))
        target_counts = df['creditworthy'].value_counts()
        colors = ['#ff6b6b', '#4ecdc4']
        ax.pie(target_counts.values, labels=['Bad Credit', 'Good Credit'], autopct='%1.1f%%', colors=colors)
        ax.set_title('Creditworthiness Distribution')
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.markdown("**Target Statistics:**")
        st.info(f"Total Records: {len(df):,}")
        st.info(f"Good Credit: {target_counts[1]:,} ({target_counts[1]/len(df)*100:.1f}%)")
        st.info(f"Bad Credit: {target_counts[0]:,} ({target_counts[0]/len(df)*100:.1f}%)")
        st.info(f"Class Imbalance Ratio: {target_counts[0]/target_counts[1]:.2f}:1")
    
    # Feature distributions
    st.markdown("### 📊 Feature Distributions")
    
    # Numerical features
    numerical_features = ['earnings_per_week', 'avg_daily_trips', 'trip_variance', 'avg_rating', 
                         'cancellation_rate', 'acceptance_rate', 'tenure_days', 'refund_rate']
    
    selected_numerical = st.multiselect(
        "Select numerical features to visualize:",
        numerical_features,
        default=['earnings_per_week', 'avg_rating', 'cancellation_rate']
    )
    
    if selected_numerical:
        fig, axes = plt.subplots(1, len(selected_numerical), figsize=(5*len(selected_numerical), 5))
        if len(selected_numerical) == 1:
            axes = [axes]
        
        for i, feature in enumerate(selected_numerical):
            axes[i].hist(df[feature], bins=30, alpha=0.7, color='skyblue', edgecolor='black')
            axes[i].set_title(f'{feature.replace("_", " ").title()}')
            axes[i].set_xlabel(feature.replace("_", " ").title())
            axes[i].set_ylabel('Frequency')
        
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()
    
    # Categorical features
    st.markdown("### 🏷️ Categorical Feature Analysis")
    categorical_features = ['location_zone', 'age_group', 'gender']
    
    col1, col2 = st.columns(2)
    
    with col1:
        for feature in categorical_features:
            fig, ax = plt.subplots(figsize=(8, 6))
            value_counts = df[feature].value_counts()
            ax.bar(value_counts.index, value_counts.values, color='lightcoral')
            ax.set_title(f'{feature.replace("_", " ").title()} Distribution')
            ax.set_xlabel(feature.replace("_", " ").title())
            ax.set_ylabel('Count')
            plt.xticks(rotation=45)
            st.pyplot(fig)
            plt.close()
    
    with col2:
        for feature in categorical_features:
            st.markdown(f"**{feature.replace('_', ' ').title()}:**")
            value_counts = df[feature].value_counts()
            for value, count in value_counts.items():
                percentage = count / len(df) * 100
                st.info(f"{value}: {count:,} ({percentage:.1f}%)")
    
    # Correlation analysis
    st.markdown("### 🔗 Correlation Analysis")
    
    # Prepare data for correlation
    df_corr = df.copy()
    df_corr['gender_encoded'] = (df_corr['gender'] == 'Female').astype(int)
    df_corr['location_urban'] = (df_corr['location_zone'] == 'Urban').astype(int)
    df_corr['age_young'] = (df_corr['age_group'] == 'Young').astype(int)
    
    numerical_corr = df_corr[['earnings_per_week', 'avg_daily_trips', 'trip_variance', 'avg_rating',
                              'cancellation_rate', 'acceptance_rate', 'tenure_days', 'refund_rate',
                              'gender_encoded', 'location_urban', 'age_young', 'creditworthy']]
    
    fig, ax = plt.subplots(figsize=(12, 10))
    correlation_matrix = numerical_corr.corr()
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    ax.set_title('Feature Correlation Matrix')
    st.pyplot(fig)
    plt.close()
    
    # Target vs features analysis
    st.markdown("### 🎯 Target vs Features Analysis")
    
    selected_feature = st.selectbox(
        "Select feature to analyze against target:",
        ['earnings_per_week', 'avg_rating', 'cancellation_rate', 'acceptance_rate', 'refund_rate']
    )
    
    col1, col2 = st.columns(2)
    
    with col1:
        fig, ax = plt.subplots(figsize=(8, 6))
        df.boxplot(column=selected_feature, by='creditworthy', ax=ax)
        ax.set_title(f'{selected_feature.replace("_", " ").title()} by Creditworthiness')
        ax.set_xlabel('Creditworthy')
        ax.set_ylabel(selected_feature.replace("_", " ").title())
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.markdown(f"**{selected_feature.replace('_', ' ').title()} Statistics by Creditworthiness:**")
        stats_by_target = df.groupby('creditworthy')[selected_feature].describe()
        st.dataframe(stats_by_target)

elif page == "🤖 Model Training":
    st.markdown('<h2 class="section-header">Model Training</h2>', unsafe_allow_html=True)
    
    if 'df' not in st.session_state:
        st.warning("⚠️ Please generate data first in the Data Generation section.")
        st.stop()
    
    df = st.session_state.df
    
    st.markdown("""
    Train machine learning models for credit scoring. We'll use Logistic Regression as a baseline
    and XGBoost as our main model, with comprehensive evaluation metrics.
    """)
    
    # Data preprocessing
    st.markdown("### 🔧 Data Preprocessing")
    
    if st.button("🔄 Preprocess Data", type="primary"):
        with st.spinner("Preprocessing data..."):
            # Encode categorical variables
            df_encoded = pd.get_dummies(df, columns=['location_zone', 'age_group', 'gender'], drop_first=False)
            
            # Separate features and target
            feature_columns = [col for col in df_encoded.columns if col != 'creditworthy' and col != 'partner_id']
            X = df_encoded[feature_columns]
            y = df_encoded['creditworthy']
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            # Store in session state
            st.session_state.X_train = X_train
            st.session_state.X_test = X_test
            st.session_state.y_train = y_train
            st.session_state.y_test = y_test
            st.session_state.X_train_scaled = X_train_scaled
            st.session_state.X_test_scaled = X_test_scaled
            st.session_state.scaler = scaler
            st.session_state.feature_columns = feature_columns
            
            st.success("✅ Data preprocessing completed!")
            st.info(f"Training set: {X_train.shape[0]:,} samples, {X_train.shape[1]} features")
            st.info(f"Test set: {X_test.shape[0]:,} samples")
    
    if 'X_train' not in st.session_state:
        st.info("Please preprocess the data first.")
        st.stop()
    
    # Model training
    st.markdown("### 🚀 Model Training")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### 📊 Logistic Regression (Baseline)")
        if st.button("🎯 Train Logistic Regression"):
            with st.spinner("Training Logistic Regression..."):
                
                lr_model = LogisticRegression(random_state=42, max_iter=1000)
                lr_model.fit(st.session_state.X_train_scaled, st.session_state.y_train)
                
                # Predictions
                lr_pred = lr_model.predict(st.session_state.X_test_scaled)
                lr_pred_proba = lr_model.predict_proba(st.session_state.X_test_scaled)[:, 1]
                
                # Metrics
                lr_accuracy = accuracy_score(st.session_state.y_test, lr_pred)
                lr_roc_auc = roc_auc_score(st.session_state.y_test, lr_pred_proba)
                
                st.session_state.lr_model = lr_model
                st.session_state.lr_pred = lr_pred
                st.session_state.lr_pred_proba = lr_pred_proba
                st.session_state.lr_accuracy = lr_accuracy
                st.session_state.lr_roc_auc = lr_roc_auc
                
                st.success("✅ Logistic Regression trained successfully!")
                st.metric("Accuracy", f"{lr_accuracy:.4f}")
                st.metric("ROC AUC", f"{lr_roc_auc:.4f}")
    
    with col2:
        st.markdown("#### 🌳 XGBoost (Main Model)")
        if st.button("🌳 Train XGBoost"):
            with st.spinner("Training XGBoost..."):
                try:
                    import xgboost as xgb
                    
                    xgb_model = xgb.XGBClassifier(
                        random_state=42,
                        n_estimators=100,
                        max_depth=6,
                        learning_rate=0.1,
                        subsample=0.8,
                        colsample_bytree=0.8
                    )
                    
                    xgb_model.fit(st.session_state.X_train_scaled, st.session_state.y_train)
                    
                    # Predictions
                    xgb_pred = xgb_model.predict(st.session_state.X_test_scaled)
                    xgb_pred_proba = xgb_model.predict_proba(st.session_state.X_test_scaled)[:, 1]
                    
                    # Metrics
                    xgb_accuracy = accuracy_score(st.session_state.y_test, xgb_pred)
                    xgb_roc_auc = roc_auc_score(st.session_state.y_test, xgb_pred_proba)
                    
                    st.session_state.xgb_model = xgb_model
                    st.session_state.xgb_pred = xgb_pred
                    st.session_state.xgb_pred_proba = xgb_pred_proba
                    st.session_state.xgb_accuracy = xgb_accuracy
                    st.session_state.xgb_roc_auc = xgb_roc_auc
                    
                    st.success("✅ XGBoost trained successfully!")
                    st.metric("Accuracy", f"{xgb_accuracy:.4f}")
                    st.metric("ROC AUC", f"{xgb_roc_auc:.4f}")
                    
                except ImportError:
                    st.error("❌ XGBoost not installed. Please install it first: `pip install xgboost`")
    
    # Model comparison
    if 'lr_model' in st.session_state and 'xgb_model' in st.session_state:
        st.markdown("### 📊 Model Comparison")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Logistic Regression Accuracy", f"{st.session_state.lr_accuracy:.4f}")
            st.metric("Logistic Regression ROC AUC", f"{st.session_state.lr_roc_auc:.4f}")
        
        with col2:
            st.metric("XGBoost Accuracy", f"{st.session_state.xgb_accuracy:.4f}")
            st.metric("XGBoost ROC AUC", f"{st.session_state.xgb_roc_auc:.4f}")
        
        with col3:
            accuracy_improvement = st.session_state.xgb_accuracy - st.session_state.lr_accuracy
            roc_improvement = st.session_state.xgb_roc_auc - st.session_state.lr_roc_auc
            
            st.metric("Accuracy Improvement", f"{accuracy_improvement:.4f}")
            st.metric("ROC AUC Improvement", f"{roc_improvement:.4f}")
        
        st.session_state.models_trained = True
        st.success("🎉 All models trained successfully! You can now proceed to Model Performance analysis.")

elif page == "📈 Model Performance":
    st.markdown('<h2 class="section-header">Model Performance Analysis</h2>', unsafe_allow_html=True)
    
    if not st.session_state.get('models_trained', False):
        st.warning("⚠️ Please train models first in the Model Training section.")
        st.stop()
    
    st.markdown("""
    Comprehensive analysis of model performance including detailed metrics, confusion matrices,
    ROC curves, and SHAP explainability analysis.
    """)
    
    # Model selection
    model_choice = st.selectbox(
        "Select model to analyze:",
        ["Logistic Regression", "XGBoost"]
    )
    
    if model_choice == "Logistic Regression":
        if 'lr_model' not in st.session_state:
            st.error("❌ Logistic Regression model not found. Please train it first.")
            st.stop()
        
        model = st.session_state.lr_model
        y_pred = st.session_state.lr_pred
        y_pred_proba = st.session_state.lr_pred_proba
        accuracy = st.session_state.lr_accuracy
        roc_auc = st.session_state.lr_roc_auc
        model_name = "Logistic Regression"
        
    else:  # XGBoost
        if 'xgb_model' not in st.session_state:
            st.error("❌ XGBoost model not found. Please train it first.")
            st.stop()
        
        model = st.session_state.xgb_model
        y_pred = st.session_state.xgb_pred
        y_pred_proba = st.session_state.xgb_pred_proba
        accuracy = st.session_state.xgb_accuracy
        roc_auc = st.session_state.xgb_roc_auc
        model_name = "XGBoost"
    
    # Performance metrics
    st.markdown(f"### 📊 {model_name} Performance Metrics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Accuracy", f"{accuracy:.4f}")
    
    with col2:
        st.metric("ROC AUC", f"{roc_auc:.4f}")
    
    with col3:
        precision = precision_score(st.session_state.y_test, y_pred)
        st.metric("Precision", f"{precision:.4f}")
    
    with col4:
        recall = recall_score(st.session_state.y_test, y_pred)
        st.metric("Recall", f"{recall:.4f}")
    
    # Detailed classification report
    st.markdown("### 📋 Classification Report")
    report = classification_report(st.session_state.y_test, y_pred, output_dict=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Detailed Metrics:**")
        for class_label in ['0', '1']:
            class_name = "Bad Credit" if class_label == '0' else "Good Credit"
            st.markdown(f"**{class_name}:**")
            st.info(f"Precision: {report[class_label]['precision']:.4f}")
            st.info(f"Recall: {report[class_label]['recall']:.4f}")
            st.info(f"F1-Score: {report[class_label]['f1-score']:.4f}")
    
    with col2:
        st.markdown("**Overall Metrics:**")
        st.info(f"Macro Avg Precision: {report['macro avg']['precision']:.4f}")
        st.info(f"Macro Avg Recall: {report['macro avg']['recall']:.4f}")
        st.info(f"Macro Avg F1-Score: {report['macro avg']['f1-score']:.4f}")
        st.info(f"Weighted Avg F1-Score: {report['weighted avg']['f1-score']:.4f}")
    
    # Confusion Matrix
    st.markdown("### 🎯 Confusion Matrix")
    
    cm = confusion_matrix(st.session_state.y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Bad Credit', 'Good Credit'],
                yticklabels=['Bad Credit', 'Good Credit'])
    ax.set_title(f'{model_name} Confusion Matrix')
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    st.pyplot(fig)
    plt.close()
    
    # ROC Curve
    st.markdown("### 📈 ROC Curve")
    
    fpr, tpr, _ = roc_curve(st.session_state.y_test, y_pred_proba)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'{model_name} ROC Curve')
    ax.legend(loc="lower right")
    ax.grid(True)
    st.pyplot(fig)
    plt.close()
    
    # SHAP Analysis (for XGBoost only)
    if model_choice == "XGBoost":
        st.markdown("### 🔍 SHAP Feature Importance Analysis")
        
        if st.button("🔍 Generate SHAP Analysis"):
            try:
                import shap
                
                with st.spinner("Generating SHAP analysis..."):
                    # Create explainer
                    explainer = shap.TreeExplainer(model)
                    
                    # Get SHAP values for test set
                    X_test_df = pd.DataFrame(st.session_state.X_test_scaled, 
                                           columns=st.session_state.feature_columns)
                    shap_values = explainer.shap_values(X_test_df)
                    
                    # Summary plot
                    fig, ax = plt.subplots(figsize=(12, 8))
                    shap.summary_plot(shap_values, X_test_df, plot_type="bar", show=False)
                    ax.set_title("SHAP Feature Importance Summary")
                    st.pyplot(fig)
                    plt.close()
                    
                    # Store SHAP values for later use
                    st.session_state.shap_values = shap_values
                    st.session_state.X_test_df = X_test_df
                    
                    st.success("✅ SHAP analysis completed!")
                    
            except ImportError:
                st.error("❌ SHAP not installed. Please install it first: `pip install shap`")
        
        # Feature importance bar chart
        if hasattr(model, 'feature_importances_'):
            st.markdown("### 🌳 XGBoost Feature Importance")
            
            feature_importance = pd.DataFrame({
                'feature': st.session_state.feature_columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            fig, ax = plt.subplots(figsize=(10, 8))
            top_features = feature_importance.head(15)
            ax.barh(range(len(top_features)), top_features['importance'])
            ax.set_yticks(range(len(top_features)))
            ax.set_yticklabels(top_features['feature'])
            ax.set_xlabel('Feature Importance')
            ax.set_title('Top 15 Feature Importances')
            ax.invert_yaxis()
            st.pyplot(fig)
            plt.close()
    
    # Prediction analysis
    st.markdown("### 🎯 Prediction Analysis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**Prediction Distribution:**")
        pred_counts = pd.Series(y_pred).value_counts()
        st.info(f"Predicted Bad Credit: {pred_counts[0]:,}")
        st.info(f"Predicted Good Credit: {pred_counts[1]:,}")
        
        # Calculate prediction confidence
        confidence = np.max(model.predict_proba(st.session_state.X_test_scaled), axis=1)
        st.info(f"Average Confidence: {confidence.mean():.4f}")
        st.info(f"Confidence Std: {confidence.std():.4f}")
    
    with col2:
        st.markdown("**Model Confidence Distribution:**")
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.hist(confidence, bins=20, alpha=0.7, color='lightblue', edgecolor='black')
        ax.set_xlabel('Prediction Confidence')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Model Confidence')
        st.pyplot(fig)
        plt.close()

elif page == "⚖️ Fairness Analysis":
    st.markdown('<h2 class="section-header">Fairness Analysis</h2>', unsafe_allow_html=True)
    
    if not st.session_state.get('models_trained', False):
        st.warning("⚠️ Please train models first in the Model Training section.")
        st.stop()
    
    st.markdown("Analyze model fairness across demographic groups using Fairlearn metrics.")
    
    # Model selection for fairness analysis
    model_choice = st.selectbox("Select model for fairness analysis:", ["XGBoost", "Logistic Regression"])
    
    if model_choice == "XGBoost":
        if 'xgb_model' not in st.session_state:
            st.error("❌ XGBoost model not found.")
            st.stop()
        y_pred = st.session_state.xgb_pred
        model_name = "XGBoost"
    else:
        if 'lr_model' not in st.session_state:
            st.error("❌ Logistic Regression model not found.")
            st.stop()
        y_pred = st.session_state.lr_pred
        model_name = "Logistic Regression"
    
    if st.button("⚖️ Analyze Fairness"):
        if fl_metrics is None:
            st.error("❌ Fairlearn not installed. Please install it first: `pip install fairlearn`")
            st.stop()
        
        with st.spinner("Analyzing fairness..."):
            # Get sensitive features
            sensitive_features = st.session_state.X_test['gender_Female']
            
            # Calculate fairness metrics
            metrics = {
                'accuracy': accuracy_score,
                'selection_rate': fl_metrics.selection_rate
            }
            
            metric_frame = fl_metrics.MetricFrame(
                metrics=metrics,
                y_true=st.session_state.y_test,
                y_pred=y_pred,
                sensitive_features=sensitive_features
            )
            
            # Display results
            st.markdown("### 📊 Fairness Metrics by Gender")
            st.dataframe(metric_frame.by_group)
            
            # Calculate disparities
            disparities = metric_frame.difference()
            st.markdown("### 📈 Fairness Disparities (Max - Min)")
            st.dataframe(disparities)
            
            # Store for mitigation
            st.session_state.metric_frame = metric_frame
            st.session_state.sensitive_features = sensitive_features
            st.session_state.fairness_analyzed = True
            
            st.success("✅ Fairness analysis completed!")

elif page == "🛠️ Fairness Mitigation":
    st.markdown('<h2 class="section-header">Fairness Mitigation</h2>', unsafe_allow_html=True)
    
    if not st.session_state.get('fairness_analyzed', False):
        st.warning("⚠️ Please run fairness analysis first.")
        st.stop()
    
    st.markdown("Apply fairness constraints to mitigate bias in the model.")
    
    if st.button("🛠️ Apply Fairness Mitigation"):
        if fl_metrics is None or fl_reductions is None:
            st.error("❌ Required packages not installed. Please install: `pip install fairlearn xgboost`")
            st.stop()
        
        import xgboost as xgb
        
        with st.spinner("Applying fairness mitigation..."):
            # Create mitigated model
            mitigated_model = fl_reductions.ExponentiatedGradient(
                estimator=xgb.XGBClassifier(random_state=42, n_estimators=100, max_depth=6),
                constraints=fl_reductions.DemographicParity(),
                max_iter=10
            )
            
            # Fit with sensitive features
            mitigated_model.fit(
                st.session_state.X_train_scaled, 
                st.session_state.y_train, 
                sensitive_features=st.session_state.X_train['gender_Female']
            )
            
            # Predictions
            mitigated_pred = mitigated_model.predict(st.session_state.X_test_scaled)
            
            # Calculate new fairness metrics
            new_metrics = {
                'accuracy': accuracy_score,
                'selection_rate': fl_metrics.selection_rate
            }
            
            new_metric_frame = fl_metrics.MetricFrame(
                metrics=new_metrics,
                y_true=st.session_state.y_test,
                y_pred=mitigated_pred,
                sensitive_features=st.session_state.sensitive_features
            )
            
            # Compare before vs after
            st.markdown("### 📊 Before vs After Mitigation")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Before Mitigation:**")
                st.dataframe(st.session_state.metric_frame.by_group)
                st.markdown(f"**Disparity:** {st.session_state.metric_frame.difference()['selection_rate']:.4f}")
            
            with col2:
                st.markdown("**After Mitigation:**")
                st.dataframe(new_metric_frame.by_group)
                st.markdown(f"**Disparity:** {new_metric_frame.difference()['selection_rate']:.4f}")
            
            # Store mitigated model
            st.session_state.mitigated_model = mitigated_model
            st.session_state.mitigated_pred = mitigated_pred
            
            st.success("✅ Fairness mitigation completed!")

elif page == "💾 Model Management":
    st.markdown('<h2 class="section-header">Model Management</h2>', unsafe_allow_html=True)
    
    st.markdown("Save and load trained models for future use.")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 💾 Save Models")
        
        if st.button("💾 Save All Models"):
            if 'xgb_model' in st.session_state:
                model_data = {
                    'xgb_model': st.session_state.xgb_model,
                    'scaler': st.session_state.scaler,
                    'feature_columns': st.session_state.feature_columns,
                    'timestamp': datetime.now().isoformat()
                }
                
                with open('nova_model.pkl', 'wb') as f:
                    pickle.dump(model_data, f)
                
                st.success("✅ Models saved successfully as 'nova_model.pkl'")
                
                # Download link
                with open('nova_model.pkl', 'rb') as f:
                    bytes_data = f.read()
                st.download_button(
                    label="📥 Download Model File",
                    data=bytes_data,
                    file_name="nova_model.pkl",
                    mime="application/octet-stream"
                )
            else:
                st.warning("⚠️ No models to save. Please train models first.")
    
    with col2:
        st.markdown("### 📂 Load Models")
        
        uploaded_file = st.file_uploader("Choose a model file (.pkl)", type=['pkl'])
        
        if uploaded_file is not None:
            if st.button("📂 Load Model"):
                try:
                    model_data = pickle.load(uploaded_file)
                    st.session_state.loaded_model = model_data
                    st.success("✅ Model loaded successfully!")
                    
                    st.markdown("**Loaded Model Info:**")
                    st.info(f"Timestamp: {model_data.get('timestamp', 'Unknown')}")
                    st.info(f"Feature Columns: {len(model_data.get('feature_columns', []))}")
                    
                except Exception as e:
                    st.error(f"❌ Error loading model: {str(e)}")
    
    # Model summary
    if 'xgb_model' in st.session_state or 'loaded_model' in st.session_state:
        st.markdown("### 📋 Model Summary")
        
        if 'xgb_model' in st.session_state:
            st.info("**Current Session Models:**")
            st.info("✅ XGBoost Model")
            st.info("✅ Data Scaler")
            st.info("✅ Feature Columns")
        
        if 'loaded_model' in st.session_state:
            st.info("**Loaded Model:**")
            st.info(f"✅ External Model File")
            st.info(f"✅ {len(st.session_state.loaded_model.get('feature_columns', []))} Features")
    
    # Clear session
    if st.button("🗑️ Clear Session"):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.success("✅ Session cleared!")
        st.rerun()
