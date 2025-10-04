import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("data/frutas.csv")
X = df[["alto", "ancho", "peso", "grosor_cascara"]].values
le = LabelEncoder(); y = le.fit_transform(df["tipo_fruta"])

X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
scaler = StandardScaler(); X_tr = scaler.fit_transform(X_tr); X_te = scaler.transform(X_te)

mlp = MLPClassifier(hidden_layer_sizes=(16,8), activation="relu", solver="adam", max_iter=800, random_state=42)
mlp.fit(X_tr, y_tr); y_pred = mlp.predict(X_te)

print(f"Accuracy: {accuracy_score(y_te, y_pred):.2%}")
print("Etiquetas:", list(le.classes_))
print("Matriz de confusión:\n", confusion_matrix(y_te, y_pred))
print("\nReporte:\n", classification_report(y_te, y_pred, target_names=le.classes_))
