# =========================
# IMPORTS
# =========================
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import root_mean_squared_error
from sklearn.linear_model import Ridge
from sklearn.feature_selection import RFECV
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

# =========================
# LOAD DATASET
# =========================
df = pd.read_csv("D:/Machine learning practical/house_price_dataset.csv")

# =========================
# DEFINE FEATURES AND TARGET
# =========================
TARGET = "Price"   # The target column in your dataset
X = df.drop(TARGET, axis=1)
y = df[TARGET]

# =========================
# TRAIN–TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# STRATEGY 1 — VIF (Check Multicollinearity)
# =========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

vif_data = pd.DataFrame()
vif_data["Feature"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X_scaled, i) for i in range(X_scaled.shape[1])]

print("\n=== VIF DATA ===")
print(vif_data)

# =========================
# STRATEGY 2 — ADD NEW FEATURE
# =========================
FEATURE_A = "Rooms"
FEATURE_B = "Bedrooms"

# Create new feature
X_train["new_feature"] = X_train[FEATURE_A] / X_train[FEATURE_B]
X_test["new_feature"] = X_test[FEATURE_A] / X_test[FEATURE_B]

# Scale the dataset
scaler2 = StandardScaler()
X_train_scaled = scaler2.fit_transform(X_train)
X_test_scaled = scaler2.transform(X_test)

# Fit OLS
model_filtered = sm.OLS(y_train, sm.add_constant(X_train_scaled)).fit()

# Predictions and RMSE
predictions_test = model_filtered.predict(sm.add_constant(X_test_scaled))
rmse_strategy2 = root_mean_squared_error(y_test, predictions_test)

print("\n=== RMSE AFTER ADDING NEW FEATURE ===")
print("RMSE:", rmse_strategy2)

# =========================
# STRATEGY 3 — RFECV FEATURE SELECTION WITH RIDGE
# =========================
ridge_model = Ridge(alpha=1.0)

# Recursive Feature Elimination with Cross-Validation
selector = RFECV(estimator=ridge_model, step=1, cv=5)
selector.fit(X_scaled, y)

# Select only the important features
selected_features = selector.support_
X_selected = X_scaled[:, selected_features]

# Fit Ridge regression using selected features
ridge_model.fit(X_selected, y)
ridge_rmse_selected = root_mean_squared_error(
    y,
    ridge_model.predict(X_selected)
)

# Show which columns were selected
selected_column_names = X.columns[selected_features]

print("\n=== RFECV RIDGE RESULTS ===")
print("Selected Features Mask:", selected_features)
print("Selected Columns:", selected_column_names.tolist())
print("RMSE (Selected Features):", ridge_rmse_selected)
