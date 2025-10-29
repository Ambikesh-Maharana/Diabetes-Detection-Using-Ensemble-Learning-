import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

data = pd.read_csv("diabetes.csv")


x = data.drop(columns=["Outcome"])
y = data["Outcome"]


x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.35, random_state=42, stratify=y)


scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)


param_grid_RF = {
    "n_estimators": [200, 400, 600],
    "max_depth": [None, 5, 10],
    "min_samples_split": [2, 5, 10]
}


grid_RF = GridSearchCV(RandomForestClassifier(random_state=42), param_grid_RF, cv=5, scoring="accuracy", verbose=2, n_jobs=-1)
grid_RF.fit(x_train_scaled, y_train)
model_RF = grid_RF.best_estimator_


param_grid_LR = {
    "C": [0.1, 1, 10],
    "penalty": ["l1", "l2"],
    "solver": ["liblinear", "saga"]
}


grid_LR = GridSearchCV(LogisticRegression(max_iter=1000, random_state=42), param_grid_LR, cv=5, scoring="accuracy", verbose=2, n_jobs=-1)
grid_LR.fit(x_train_scaled, y_train)
model_LR = grid_LR.best_estimator_


ensemble_model = VotingClassifier(
    estimators=[('random_forest', model_RF), ('logistic_regression', model_LR)],
    voting='soft'
)
ensemble_model.fit(x_train_scaled, y_train)


y_pred_ensemble = ensemble_model.predict(x_test_scaled)


accuracy_ensemble = accuracy_score(y_test, y_pred_ensemble)
print("Ensemble Model Accuracy:", accuracy_ensemble)
print("\nEnsemble Model Classification Report:\n", classification_report(y_test, y_pred_ensemble))
print("\nEnsemble Model Confusion Matrix:\n", confusion_matrix(y_test, y_pred_ensemble))


joblib.dump(scaler, 'scaler.pkl')
joblib.dump(ensemble_model, 'ensemble_model.pkl')