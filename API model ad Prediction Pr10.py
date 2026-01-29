# Import necessary libraries
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load the dataset
df = pd.read_csv(r"D:\Machine learning practical\Ecommerce Customers.csv")

# Clean the column names (optional but safe)
df.columns = df.columns.str.strip()

# Print actual columns (to verify)
print("Columns in dataset:")
print(df.columns)

# Select features based on actual CSV columns
features = ['Price', 'Rating', 'NumReviews', 'StockQuantity', 'Discount']
label = 'Sales'

# Extract input features (X) and output label (y)
X = df[features]
y = df[label]

# Split the data into training/testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.4,
    random_state=42
)

# Create and train the Linear Regression model
regression_model = LinearRegression()
regression_model.fit(X_train, y_train)

# Make predictions
predictions = regression_model.predict(X_test)

# Print predictions
print("\nModel Predictions:")
print(predictions)

# Save the trained model into a file
pickle.dump(regression_model, open("model.pkl", "wb"))

print("\nModel saved successfully as model.pkl")
