import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)

# Load the dataset
df = pd.read_csv("creditcard.csv")

'''
# Basic inspection of data
print("Dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().max())
print("\nClass distribution:")
print(df["Class"].value_counts())
print("\nFraud percentage:", f"{df['Class'].mean() * 100:.4f}%")
'''

# Seperate the features and the target
X = df.drop(columns=["Class"])
y = df["Class"]

# First split 
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42
) # 70% Train, 30% Temp (Validation + Test)

# Second split
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
) # Splits the 30% Temp evenly into 15% validation and 15% Test

# Fit the scaler only on the training data
scaler = RobustScaler()
X_train_scaled = scaler.fit_transform(X_train) # Transform the split
X_val_scaled = scaler.transform(X_val) # Transform the split
X_test_scaled = scaler.transform(X_test) # Transform the split

'''
# Verify the split sizes and fraud counts
print("\nSplit Verification")
print(f"Train: {X_train_scaled.shape[0]} rows | Frauds: {y_train.sum()} ({y_train.mean()*100:.4f}%)")
print(f"Val:   {X_val_scaled.shape[0]} rows | Frauds: {y_val.sum()} ({y_val.mean()*100:.4f}%)")
print(f"Test:  {X_test_scaled.shape[0]} rows | Frauds: {y_test.sum()} ({y_test.mean()*100:.4f}%)")
'''

# Training the basline linear SVM with balanced class weights
linear_svm = LinearSVC(class_weight="balanced", C=1.0, max_iter=5000, random_state=42)
linear_svm.fit(X_train_scaled, y_train)

# Predicting the labels and continuous decision scores on the validation set
val_preds = linear_svm.predict(X_val_scaled)
val_scores = linear_svm.decision_function(X_val_scaled)

'''
# Evaluataion of the Validation set
print("\nBaseline Linear SVC (Validation Set)")
print("Confusion Matrix:\n", confusion_matrix(y_val, val_preds))
print("\nClassification Report:")
print(classification_report(y_val, val_preds, digits=4))
print(f"PR-AUC (Average Precision): {average_precision_score(y_val, val_scores):.4f}")
print(f"ROC-AUC:                    {roc_auc_score(y_val, val_scores):.4f}")
'''
