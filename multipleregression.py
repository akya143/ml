import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Creating synthetic data for demonstration purposes
np.random.seed(0)

# Two independent variables
X1 = np.random.rand(100, 1)
X2 = np.random.rand(100, 1)

# Dependent variable with noise
y = 10 * X1 + 5 * X2 + 2 + np.random.randn(100, 1)

# Convert to DataFrame
data = pd.DataFrame({
    'X1': X1.flatten(),
    'X2': X2.flatten(),
    'y': y.flatten()
})

# Visualize X1 vs y (optional scatter)
plt.scatter(data['X1'], data['y'])
plt.xlabel('Independent Variable (X1)')
plt.ylabel('Dependent Variable (y)')
plt.title('Sample Data for Multiple Linear Regression')
plt.show()

from sklearn.model_selection import train_test_split

# Combining X1 and X2 into one feature matrix
X = data[['X1', 'X2']].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Fit model
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Mean Squared Error
mse = mean_squared_error(y_test, y_pred)

# R-squared
r_squared = r2_score(y_test, y_pred)

# Display MSE and R²
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"R-squared (R²): {r_squared:.2f}")

# Plot actual vs predicted (line plot not possible with 2 variables)
plt.scatter(y_test, y_pred)
plt.xlabel('Actual Values')
plt.ylabel('Predicted Values')
plt.title('Actual vs Predicted (Multiple Linear Regression)')
plt.show()
