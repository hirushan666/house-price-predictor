from sklearn.datasets import fetch_california_housing
import pandas as pd

import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

from sklearn.metrics import mean_squared_error


# Load dataset
housing = fetch_california_housing()

# Convert to dataframe
df = pd.DataFrame(housing.data, columns=housing.feature_names)

# Add target column
df["Price"] = housing.target

print(df.head())


df.hist(figsize=(12,8))
plt.show()

X = df.drop("Price", axis=1)
y = df["Price"]

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print(predictions[:5])

error = mean_squared_error(y_test, predictions)
print("Error:", error)