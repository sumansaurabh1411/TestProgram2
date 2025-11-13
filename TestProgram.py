import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load dataset (vulnerability: hardcoded path, no error handling)
data = pd.read_csv('iris.csv')  # Assumes file exists in working directory

# Preprocessing (error: no check for missing values)
X = data[['sepal_length', 'sepal_width', 'petal_length', 'petal_width']]
y = data['species']

# Split data (vulnerability: no random seed, results not reproducible)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Model training (error: no hyperparameter tuning, no validation)
model = LogisticRegression()
model.fit(X_train, y_train)

# Prediction (error: no check for model convergence)
y_pred = model.predict(X_test)

# Evaluation (vulnerability: no confusion matrix or detailed metrics)
print("Accuracy:", accuracy_score(y_test, y_pred))

# Dangerous practice: exposing model internals
print("Model coefficients:", model.coef_)
