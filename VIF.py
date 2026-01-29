#strategy 1
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Calculate VIF for each feature
vif_data = pd.read_csv("C:/Users/rOax/Desktop/Machine learning practical/enjoysport.csv")
vif_data["Feature"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X_scaled, i) for i in range(X_scaled.shape[1])]
print(vif_data)

#strategy 2
# Create new feature representing the ratio of bedrooms to total rooms
X_train['new_feature'] = X_train['feature_A'] / X_train['feature_B']
X_test['new_feature'] = X_test['feature_A'] / X_test['feature_B']

# Scale the new feature along with the rest of the features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Fit the linear regression model again with the filtered and scaled dataset
model_filtered = sm.OLS(y_train, sm.add_constant(X_train_scaled)).fit()

# Evaluate model performance
predictions_test = model_filtered.predict(sm.add_constant(X_test_scaled))
rmse = np.sqrt(mean_squared_error(y_test, predictions_test))

#strategy 3
from sklearn.feature_selection import RFECV
from sklearn.linear_model import Ridge

# Initialize Ridge regression model
ridge_model = Ridge(alpha=1.0)

# Initialize Recursive Feature Elimination with Cross-Validation
selector = RFECV(estimator=ridge_model, step=1, cv=5)
selector = selector.fit(X_scaled, y)

# Refit the model using selected features
ridge_model.fit(X_scaled[:, selector.support_], y)
ridge_rmse_selected = mean_squared_error(y, ridge_model.predict(X_scaled[:, selector.support_]), squared=False)
