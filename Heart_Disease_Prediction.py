import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Dataset
heart_data = pd.read_csv("heart_disease_data.csv")

# Dataset Information
print("First 5 Rows:")
print(heart_data.head())

print("\nDataset Shape:")
print(heart_data.shape)

print("\nDataset Information:")
print(heart_data.info())

print("\nMissing Values:")
print(heart_data.isnull().sum())

print("\nStatistical Summary:")
print(heart_data.describe())

print("\nTarget Distribution:")
print(heart_data['target'].value_counts())

# Split Features and Target
X = heart_data.drop(columns=['target'])
Y = heart_data['target']

# Train-Test Split
X_train, X_test, Y_train, Y_test = train_test_split(
    X,
    Y,
    test_size=0.2,
    stratify=Y,
    random_state=2
)

print("\nTraining and Testing Data Shapes:")
print(X.shape, X_train.shape, X_test.shape)

# Model Training
model = LogisticRegression(max_iter=5000)
model.fit(X_train, Y_train)

# Training Accuracy
X_train_prediction = model.predict(X_train)
training_data_accuracy = accuracy_score(Y_train, X_train_prediction)

print("\nAccuracy on Training Data:", training_data_accuracy)

# Testing Accuracy
X_test_prediction = model.predict(X_test)
test_data_accuracy = accuracy_score(Y_test, X_test_prediction)

print("Accuracy on Test Data:", test_data_accuracy)

# Predictive System
input_data = (62, 0, 0, 140, 268, 0, 0, 160, 0, 3.6, 0, 2, 2)

input_df = pd.DataFrame(
    [input_data],
    columns=X.columns
)

prediction = model.predict(input_df)

print("\nPrediction Result:", prediction)

if prediction[0] == 0:
    print("The Person does NOT have Heart Disease")
else:
    print("The Person HAS Heart Disease")