# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# -------------------------
# 1. Sample dataset
# -------------------------
data = {
    'Square_Feet': [1500, 1800, 2400, 3000, 3500, 4000, 4200, 5000, 6000, 8000],
    'Bedrooms': [3, 3, 4, 4, 5, 5, 5, 6, 6, 7],
    'Bathrooms': [2, 2, 3, 3, 4, 4, 4, 5, 5, 6],
    'Price': [250000, 290000, 360000, 400000, 480000, 530000, 560000, 620000, 710000, 850000]
}

df = pd.DataFrame(data)

# -------------------------
# 2. Define features and target
# -------------------------
X = df[['Square_Feet', 'Bedrooms', 'Bathrooms']]  # Features
y = df['Price']                                   # Target

# -------------------------
# 3. Split into training and testing sets
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -------------------------
# 4. Train Linear Regression model
# -------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# -------------------------
# 5. Make predictions
# -------------------------
y_pred = model.predict(X_test)

# -------------------------
# 6. Evaluate the model
# -------------------------
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R-squared Score:", r2_score(y_test, y_pred))

# -------------------------
# 7. Display coefficients
# -------------------------
print("\nIntercept:", model.intercept_)
print("Coefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"{feature}: {coef:.2f}")

# -------------------------
# 8. Predict a new house price
# -------------------------
# ✅ FIXED: Convert list to 2D numpy array for prediction
new_house = np.array([[3200, 4, 3]])  # Example: 3200 sqft, 4 beds, 3 baths
predicted_price = model.predict(new_house)

print("\nPredicted Price for new house:", round(predicted_price[0], 2))