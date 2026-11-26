import pandas as pd
import pickle

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

data = pd.read_csv("dataset.csv")

X = data[["Hours"]]
y = data["Marks"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

prediction = model.predict(X_test)

print("MAE:", mean_absolute_error(y_test, prediction))
print("R2 Score:", r2_score(y_test, prediction))

with open("model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model saved successfully!")