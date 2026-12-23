"""Rebuilds preprocessor_tree.pkl and checks it against the notebook's test results."""
import pickle
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

df = pd.read_csv("HR.csv", encoding="utf-8-sig")
df = df.drop(columns=["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"])
X, y = df.drop(columns="Attrition"), (df["Attrition"] == "Yes").astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

num = X.select_dtypes("number").columns.tolist()
cat = [c for c in X.columns if c not in num]
pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
                         ("num", StandardScaler(), num)]).fit(X_train)
with open("gradient_boosting_model.pkl", "rb") as f:
    model = pickle.load(f)
pred = model.predict(pre.transform(X_test))
print("Accuracy:", accuracy_score(y_test, pred))
print(confusion_matrix(y_test, pred))
with open("preprocessor_tree.pkl", "wb") as f:
    pickle.dump(pre, f)
