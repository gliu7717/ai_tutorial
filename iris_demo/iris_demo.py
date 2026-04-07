import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
iris = load_iris()
df = pd.DataFrame(data=iris.data, columns=iris.feature_names)
df["target"] = iris.target
print(df.head())
print(df.info())
print(df.describe())

X= df.drop("target", axis=1)
Y = df["target"]
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.3, random_state=42, stratify=Y)
print("train set shape:", X_train.shape)
print("test set shape:", X_test.shape)
X_train,X_val, Y_train, Y_val = train_test_split(X_train, Y_train, test_size=0.2, random_state=42, stratify=Y_train)
print("train set shape:", X_train.shape) 
print("validation set shape:", X_val.shape)  
print("test set shape:", X_test.shape)
print("Feature means:\n", X_train.mean())
print("Feature means (test):\n", X_test.mean())

