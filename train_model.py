
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Create model folder
os.makedirs("model", exist_ok=True)

# Load dataset
df = pd.read_csv("CollegePlacement.csv")

# Encode categorical columns
label_encoders = {}

for col in df.columns:
    if df[col].dtype == "object":
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

# Features and Target
X = df.drop(["Placement", "College_ID"], axis=1)
y = df["Placement"]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42
)

# Models
models = {
    "logistic": LogisticRegression(),
    "decision_tree": DecisionTreeClassifier(),
    "random_forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )
}

# Train models
accuracy_scores = {}

for name, model in models.items():

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    accuracy_scores[name] = round(acc * 100, 2)

    print(f"{name} Accuracy: {acc*100:.2f}%")

    joblib.dump(model, f"model/{name}.pkl")

# Save scaler and encoders
joblib.dump(scaler, "model/scaler.pkl")
joblib.dump(label_encoders, "model/encoders.pkl")
joblib.dump(accuracy_scores, "model/accuracies.pkl")

print("\nAll models trained and saved successfully!")

