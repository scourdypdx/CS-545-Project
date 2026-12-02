import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.svm import (
    LinearSVC,
    SVC 
)
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score,
    roc_auc_score,
)
import numpy as np
from sklearn.metrics import precision_recall_curve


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

# Fast, stratified/undersampled training subset for hyperparameter search
rng = np.random.default_rng(42)
fraud_idx = np.where(y_train.values == 1)[0]
legit_idx = np.where(y_train.values == 0)[0]
sampled_legit_idx = rng.choice(legit_idx, size=15000, replace=False)

sub_idx = np.concatenate([fraud_idx, sampled_legit_idx])
X_train_sub = X_train_scaled[sub_idx]
y_train_sub = y_train.values[sub_idx]

print(f"\nTuning RBF SVM on {len(y_train_sub)} training rows ({y_train_sub.sum()} frauds)...")
print(f"{'C':<6} | {'gamma':<8} | {'PR-AUC':<8} | {'ROC-AUC':<8} | {'Precision':<10} | {'Recall':<8} | {'F1':<8}")
print("-" * 70)

best_pr_auc = -1.0
best_params = None

for C in [0.1, 1.0, 10.0]:
    for gamma in ["scale", 0.01, 0.001]:
        rbf_svm = SVC(kernel="rbf", C=C, gamma=gamma, class_weight="balanced", random_state=42)
        rbf_svm.fit(X_train_sub, y_train_sub)

        scores = rbf_svm.decision_function(X_val_scaled)
        preds = rbf_svm.predict(X_val_scaled)

        pr_auc = average_precision_score(y_val, scores)
        roc_auc = roc_auc_score(y_val, scores)
        cm = confusion_matrix(y_val, preds)
        tn, fp, fn, tp = cm.ravel()
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        print(f"{C:<6} | {str(gamma):<8} | {pr_auc:<8.4f} | {roc_auc:<8.4f} | {prec:<10.4f} | {rec:<8.4f} | {f1:<8.4f}")

        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_params = (C, gamma)

print(f"\nBest RBF-SVM params by Validation PR-AUC: C = {best_params[0]}, gamma = {best_params[1]} (PR-AUC = {best_pr_auc:.4f})")

# Training the final RBF-SVM on the full training set that uses the best hyperparameters
print("\nTraining final RBF-SVM (C=10.0, gamma=0.001) on full training set...")
final_rbf = SVC(kernel="rbf", C=10.0, gamma=0.001, class_weight="balanced", cache_size=1000, random_state=42)
final_rbf.fit(X_train_scaled, y_train)
