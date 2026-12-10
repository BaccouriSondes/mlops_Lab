import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

# 1. Load dataset
url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv"
data = pd.read_csv(url)

# 2. Feature engineering
data["sepal_area"] = data["sepal_length"] * data["sepal_width"]
data["petal_area"] = data["petal_length"] * data["petal_width"]

# 3. Features and target
X = data.drop("species", axis=1)
y = data["species"]

# 4. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# 5. ML pipeline
pipeline = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# 6. Training
pipeline.fit(X_train, y_train)

# 7. Prediction
y_pred = pipeline.predict(X_test)

# 8. Evaluation
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Accuracy: {accuracy:.2f}")
print(classification_report(y_test, y_pred))
