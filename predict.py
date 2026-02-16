import pandas as pd
import joblib
import numpy as np

# ============================================
# LOAD SAVED MODEL, SCALER, AND FEATURES
# ============================================

print("Loading model...")
model = joblib.load('tourism_model.pkl')
scaler = joblib.load('tourism_scaler.pkl')
feature_names = joblib.load('feature_names.pkl')

print("✓ Model loaded successfully!")
print(f"✓ Expected features: {len(feature_names)}")

# ============================================
# EXAMPLE: PREDICT FOR NEW DATA
# ============================================

# Example new tourist destination data
# You need to provide values for ALL features (after one-hot encoding)

new_data = {
    'Visitors': 500000,
    'Rating': 4.2,
    'Accommodation_Available': 1,  # 1 = Yes, 0 = No
    'Country_Brazil': 0,
    'Country_China': 0,
    'Country_Egypt': 0,
    'Country_France': 0,
    'Country_India': 1,  # This is India
    'Country_USA': 0,
    'Category_Beach': 0,
    'Category_Cultural': 1,  # This is Cultural
    'Category_Historical': 0,
    'Category_Nature': 0,
    'Category_Urban': 0
}

# Convert to DataFrame
new_df = pd.DataFrame([new_data])

# Ensure columns are in the correct order
new_df = new_df[feature_names]

print(f"\nNew data shape: {new_df.shape}")
print(f"New data:\n{new_df}")

# Scale the data
new_data_scaled = scaler.transform(new_df)

# Make prediction
prediction = model.predict(new_data_scaled)[0]

print(f"\n{'='*60}")
print(f"PREDICTION RESULT")
print(f"{'='*60}")
print(f"Predicted Revenue: ${prediction:,.2f}")
print(f"{'='*60}")