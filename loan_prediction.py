import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
import seaborn as sns
import matplotlib.pyplot as plt

print("📥 Loading dataset...")

# Load your CSV
df = pd.read_csv("Loan_default.csv")
print("Dataset Loaded Successfully!\n")
print(df.head(), "\n")

# Encode categorical columns
for col in df.select_dtypes(include="object"):
    df[col] = df[col].astype("category").cat.codes

# Set target
target_col = "Default"

# Features and target
X = df.drop(target_col, axis=1)
y = df[target_col]

# Scale numerical features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Train models
dt_model = DecisionTreeClassifier()
rf_model = RandomForestClassifier(n_estimators=200)

dt_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

# Evaluate function
def evaluate(model, name):
    y_pred = model.predict(X_test)
    print(f"\n🔍 {name} Model Results:")
    print("Accuracy :", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall   :", recall_score(y_test, y_pred))
    print("F1 Score :", f1_score(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{name} Confusion Matrix")
    plt.show()

# Show evaluation
evaluate(dt_model, "Decision Tree")
evaluate(rf_model, "Random Forest")

# Feature importance
plt.barh(X.columns, rf_model.feature_importances_)
plt.title("Feature Importance (Random Forest)")
plt.show()

# ---------------------------
# Terminal input — one line
# ---------------------------
print("\n🔮 LOAN DEFAULT PREDICTION — Terminal Input Mode")
print(f"Enter values for all {len(X.columns)} features separated by commas in the same order as below:")
print(X.columns.tolist())

user_input = input("\nEnter values: ")

# Convert input to array
try:
    user_values = np.array([float(x.strip()) for x in user_input.split(",")]).reshape(1, -1)
except:
    print("⚠️ ERROR: Make sure you entered all values correctly, separated by commas.")
    exit()

# Scale input
user_scaled = scaler.transform(user_values)

# Predict
prediction = rf_model.predict(user_scaled)[0]

print("\n📢 FINAL RESULT:")
if prediction == 1:
    print("⚠️ HIGH RISK — Customer may DEFAULT on the loan.")
else:
    print("✅ SAFE — Customer is NOT likely to default.")
