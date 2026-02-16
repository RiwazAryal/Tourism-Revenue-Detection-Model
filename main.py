# main.py - Tourism Revenue Prediction Model

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. LOAD AND PREPARE DATA
# ============================================

print("Loading data...")
df = pd.read_csv('tourism_dataset.csv')  # Replace with your file path

# Drop Location column (random ID)
df = df.drop('Location', axis=1)

# One Hot Encoding
df = pd.get_dummies(df, columns=['Country', 'Category'], drop_first=True)

# Convert Accommodation_Available to binary
df['Accommodation_Available'] = df['Accommodation_Available'].map({'Yes': 1, 'No': 0})

print(f"Dataset shape: {df.shape}")
print(f"Features: {df.columns.tolist()}")

# ============================================
# 2. SEPARATE FEATURES AND TARGET
# ============================================

X = df.drop('Revenue', axis=1)
y = df['Revenue']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")

# ============================================
# 3. TRAIN-TEST SPLIT
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set: {X_train.shape}")
print(f"Test set: {X_test.shape}")

# ============================================
# 4. FEATURE SCALING
# ============================================

print("\nScaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ============================================
# 5. TRAIN MODELS
# ============================================

print("\n" + "="*60)
print("TRAINING MODELS...")
print("="*60)

# Model 1: Linear Regression
print("\n1. Training Linear Regression...")
lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train)
lr_pred = lr_model.predict(X_test_scaled)

# Model 2: Random Forest
print("2. Training Random Forest...")
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_scaled, y_train)
rf_pred = rf_model.predict(X_test_scaled)

# Model 3: Gradient Boosting
print("3. Training Gradient Boosting...")
gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
gb_model.fit(X_train_scaled, y_train)
gb_pred = gb_model.predict(X_test_scaled)

print("\n✓ All models trained successfully!")

# ============================================
# 6. EVALUATE MODELS
# ============================================

print("\n" + "="*60)
print("MODEL EVALUATION")
print("="*60)

models_data = [
    ("Linear Regression", lr_pred),
    ("Random Forest", rf_pred),
    ("Gradient Boosting", gb_pred)
]

results = []

for model_name, predictions in models_data:
    r2 = r2_score(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    mae = mean_absolute_error(y_test, predictions)
    
    print(f"\n{model_name}:")
    print(f"  R² Score: {r2:.4f}")
    print(f"  RMSE:     {rmse:,.2f}")
    print(f"  MAE:      {mae:,.2f}")
    
    results.append({
        'Model': model_name,
        'R2': r2,
        'RMSE': rmse,
        'MAE': mae
    })

# Find best model
results_df = pd.DataFrame(results)
best_model_name = results_df.loc[results_df['R2'].idxmax(), 'Model']
best_r2 = results_df['R2'].max()

print("\n" + "="*60)
print(f"🏆 BEST MODEL: {best_model_name} (R² = {best_r2:.4f})")
print("="*60)

# ============================================
# 7. SAVE THE BEST MODEL AND SCALER
# ============================================

print("\nSaving model and scaler...")

# Determine which model is best
if best_model_name == "Linear Regression":
    best_model = lr_model
elif best_model_name == "Random Forest":
    best_model = rf_model
else:
    best_model = gb_model

# Save model and scaler
joblib.dump(best_model, 'tourism_model.pkl')
joblib.dump(scaler, 'tourism_scaler.pkl')

# Also save feature names for future use
feature_names = X.columns.tolist()
joblib.dump(feature_names, 'feature_names.pkl')

print(f"\n✓ Saved files:")
print("  - tourism_model.pkl (trained model)")
print("  - tourism_scaler.pkl (fitted scaler)")
print("  - feature_names.pkl (feature column names)")

# ============================================
# 8. DEMONSTRATION: LOAD AND PREDICT
# ============================================

print("\n" + "="*60)
print("TESTING MODEL LOADING AND PREDICTION")
print("="*60)

# Load saved model and scaler
loaded_model = joblib.load('tourism_model.pkl')
loaded_scaler = joblib.load('tourism_scaler.pkl')
loaded_features = joblib.load('feature_names.pkl')

print("\n✓ Model and scaler loaded successfully!")

# Make a prediction on one test sample
sample_index = 0
sample_data = X_test.iloc[[sample_index]]
sample_actual = y_test.iloc[sample_index]

# Scale and predict
sample_scaled = loaded_scaler.transform(sample_data)
sample_prediction = loaded_model.predict(sample_scaled)[0]

print(f"\nSample Prediction:")
print(f"  Actual Revenue:    ${sample_actual:,.2f}")
print(f"  Predicted Revenue: ${sample_prediction:,.2f}")
print(f"  Difference:        ${abs(sample_actual - sample_prediction):,.2f}")

print("\n" + "="*60)
print("PIPELINE COMPLETE!")
print("="*60)
print("\nYour model is ready for deployment!")
print("Use 'tourism_model.pkl' and 'tourism_scaler.pkl' for predictions.")