import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

print("Loading data...")
df = pd.read_csv("loan_data.csv")

print("Splitting data...")
X = df.iloc[:, :-1]  # everything except Approved
y = df.iloc[:, -1]  # only Approved column

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

print("Training decision tree...")
model = DecisionTreeClassifier()
model.fit(X_train, y_train)

pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred) * 100
print(f"Accuracy: {accuracy:.1f}%")
