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
    precision_recall_curve,
    roc_curve,
    ConfusionMatrixDisplay
)
import numpy as np
import matplotlib.pyplot as plt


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

# Verify the split sizes and fraud counts
print("\nSplit Verification")
print(f"Train: {X_train_scaled.shape[0]} rows | Frauds: {y_train.sum()} ({y_train.mean()*100:.4f}%)")
print(f"Val:   {X_val_scaled.shape[0]} rows | Frauds: {y_val.sum()} ({y_val.mean()*100:.4f}%)")
print(f"Test:  {X_test_scaled.shape[0]} rows | Frauds: {y_test.sum()} ({y_test.mean()*100:.4f}%)")

# Tuning and training the basline linear SVM with balanced class weights
print("\nTuning LinearSVC across C...")
best_lin_pr = -1.0
best_lin_C = 1.0
linear_svm = None

for C in [0.001, 0.01, 0.1, 1.0, 10.0]:
    lin_clf = LinearSVC(class_weight="balanced", C=C, max_iter=10000, random_state=42)
    lin_clf.fit(X_train_scaled, y_train)
    scores_lin = lin_clf.decision_function(X_val_scaled)
    pr_lin = average_precision_score(y_val, scores_lin)
    print(f"C = {C:<6} | Val PR-AUC = {pr_lin:.4f} | Val ROC-AUC = {roc_auc_score(y_val, scores_lin):.4f}")
    if pr_lin > best_lin_pr:
        best_lin_pr = pr_lin
        best_lin_C = C
        linear_svm = lin_clf

# Predicting the labels and continuous decision scores on the validation set
val_preds = linear_svm.predict(X_val_scaled)
val_scores = linear_svm.decision_function(X_val_scaled)

# Sweep the thresholds on the Validation set for LinearSVC to maximize the F1 Score
prec_l, rec_l, thresh_l = precision_recall_curve(y_val, val_scores)
f1_l = (2 * prec_l[:-1] * rec_l[:-1]) / (prec_l[:-1] + rec_l[:-1] + 1e-12)
best_lin_thresh = thresh_l[np.argmax(f1_l)]

print(f"\nBest LinearSVC: C = {best_lin_C} (Val PR-AUC = {best_lin_pr:.4f}, Optimal Threshold = {best_lin_thresh:.4f})")

# Evaluataion of the Validation set
print("\nBaseline Linear SVC (Validation Set)")
print("Confusion Matrix:\n", confusion_matrix(y_val, val_preds))
print("\nClassification Report:")
print(classification_report(y_val, val_preds, digits=4))
print(f"PR-AUC (Average Precision): {average_precision_score(y_val, val_scores):.4f}")
print(f"ROC-AUC:                    {roc_auc_score(y_val, val_scores):.4f}")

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
    for gamma in [0.01, 0.001, 0.0005, 0.0001]:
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

best_C, best_gamma = best_params
print(f"\nBest RBF-SVM params by Validation PR-AUC: C = {best_C}, gamma = {best_gamma} (PR-AUC = {best_pr_auc:.4f})")

# Training the final RBF-SVM on the full training set that uses the best hyperparameters
print(f"\nTraining final RBF-SVM (C={best_C}, gamma={best_gamma}) on full training set...")
final_rbf = SVC(kernel="rbf", C=best_C, gamma=best_gamma, class_weight="balanced", cache_size=1000, random_state=42)
final_rbf.fit(X_train_scaled, y_train)

# Number of support vectors per class for the final RBF-SVM
print("Support vectors per class:", final_rbf.n_support_)

# Get continous decisison scores on the Validation set
val_scores = final_rbf.decision_function(X_val_scaled)
val_default_preds = (val_scores >= 0.0).astype(int)

print("\nFull RBF-SVM on Validation Set")
print("Confusion Matrix:\n", confusion_matrix(y_val, val_default_preds))
print(f"PR-AUC:  {average_precision_score(y_val, val_scores):.4f}")
print(f"ROC-AUC: {roc_auc_score(y_val, val_scores):.4f}")

# Sweep the thresholds on the Validation set to maximize the F1 Score
precisions, recalls, thresholds = precision_recall_curve(y_val, val_scores)
f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

val_tuned_preds = (val_scores >= best_threshold).astype(int)

print(f"\nFull RBF-SVM on Validation Set (Optimal Threshold = {best_threshold:.4f})")
print("Confusion Matrix:\n", confusion_matrix(y_val, val_tuned_preds))
print(classification_report(y_val, val_tuned_preds, digits=4))

# Final evaluation on the untouched test set using validation tuned threshold
test_scores_linear = linear_svm.decision_function(X_test_scaled)
test_scores_rbf = final_rbf.decision_function(X_test_scaled)

test_preds_linear = (test_scores_linear >= 0.0).astype(int)
test_preds_linear_tuned = (test_scores_linear >= best_lin_thresh).astype(int)
test_preds_rbf_default = (test_scores_rbf >= 0.0).astype(int)
test_preds_rbf_tuned = (test_scores_rbf >= best_threshold).astype(int)

print("=" * 50)
# Header uses the real test set size and fraud count
print(f"FINAL TEST SET EVALUATION ({len(y_test)} transactions, {y_test.sum()} frauds)")
print("=" * 50)

print(f"\n1.) Baseline LinearSVC (C = {best_lin_C}, Default Threshold = 0.0):")
print("Confusion Matrix:\n", confusion_matrix(y_test, test_preds_linear))
print(f"PR-AUC: {average_precision_score(y_test, test_scores_linear):.4f} | ROC-AUC: {roc_auc_score(y_test, test_scores_linear):.4f}")
print(classification_report(y_test, test_preds_linear, digits=4))

print(f"\n2.) LinearSVC (C = {best_lin_C}, Validation-Tuned Threshold = {best_lin_thresh:.4f}):")
print("Confusion Matrix:\n", confusion_matrix(y_test, test_preds_linear_tuned))
print(classification_report(y_test, test_preds_linear_tuned, digits=4))

print(f"\n3.) Full RBF SVM (C = {best_C}, gamma = {best_gamma}, Default Threshold = 0.0):")
print("Confusion Matrix:\n", confusion_matrix(y_test, test_preds_rbf_default))
print(f"PR-AUC: {average_precision_score(y_test, test_scores_rbf):.4f} | ROC-AUC: {roc_auc_score(y_test, test_scores_rbf):.4f}")
print(classification_report(y_test, test_preds_rbf_default, digits=4))

print(f"\n4.) Full RBF SVM (C = {best_C}, gamma = {best_gamma}, Validation-Tuned Threshold = {best_threshold:.4f}):")
print("Confusion Matrix:\n", confusion_matrix(y_test, test_preds_rbf_tuned))
print(classification_report(y_test, test_preds_rbf_tuned, digits=4))

# Bootstrap 95% confidence intervals for the test set PR-AUC
boot_rng = np.random.default_rng(0)

def boot_pr_auc_ci(y_true, scores, n=500):
    y_arr = y_true.values
    vals = []
    for _ in range(n):
        idx = boot_rng.integers(0, len(y_arr), len(y_arr))
        if y_arr[idx].sum() == 0:
            continue
        vals.append(average_precision_score(y_arr[idx], scores[idx]))
    return np.percentile(vals, [2.5, 97.5])

lin_lo, lin_hi = boot_pr_auc_ci(y_test, test_scores_linear)
rbf_lo, rbf_hi = boot_pr_auc_ci(y_test, test_scores_rbf)
print("\nBootstrap 95% CI for Test PR-AUC")
print(f"LinearSVC: [{lin_lo:.4f}, {lin_hi:.4f}]")
print(f"RBF-SVM:   [{rbf_lo:.4f}, {rbf_hi:.4f}]")

# Cost based comparison using the Amount column
amount = X_test["Amount"].values
y_arr = y_test.values

def fraud_cost(preds, review_cost=1.0):
    missed = amount[(y_arr == 1) & (preds == 0)].sum()
    false_alarms = ((y_arr == 0) & (preds == 1)).sum() * review_cost
    return missed + false_alarms

print("\nCost Comparison on Test Set")
print("Cost, no model (flag nothing):", amount[y_arr == 1].sum())
print("Cost, Linear default:", fraud_cost(test_preds_linear))
print("Cost, Linear tuned:", fraud_cost(test_preds_linear_tuned))
print("Cost, RBF default:", fraud_cost(test_preds_rbf_default))
print("Cost, RBF tuned:", fraud_cost(test_preds_rbf_tuned))

# Generate side by side Precision Recall & ROC Curves
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Left Panel - Precision Recall Curve
prec_lin, rec_lin, _ = precision_recall_curve(y_test, test_scores_linear)
prec_rbf, rec_rbf, _ = precision_recall_curve(y_test, test_scores_rbf)

axes[0].plot(rec_lin, prec_lin, linestyle="--", linewidth=2,
             label=f"LinearSVC C={best_lin_C} (PR-AUC = {average_precision_score(y_test, test_scores_linear):.4f})")
axes[0].plot(rec_rbf, prec_rbf, linewidth=2.2,
             label=f"RBF-SVM C={best_C}, γ={best_gamma} (PR-AUC = {average_precision_score(y_test, test_scores_rbf):.4f})")
axes[0].axhline(y=y_test.mean(), color="gray", linestyle=":", label=f"No-Skill Baseline ({y_test.mean():.4f})")
axes[0].set_title("Test Set Precision-Recall Curve", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Recall (Fraud Catch Rate)")
axes[0].set_ylabel("Precision")
axes[0].legend(loc="upper right", fontsize=9)
axes[0].grid(True, linestyle="--", alpha=0.4)

# Right Panel - ROC Curve
fpr_lin, tpr_lin, _ = roc_curve(y_test, test_scores_linear)
fpr_rbf, tpr_rbf, _ = roc_curve(y_test, test_scores_rbf)

axes[1].plot(fpr_lin, tpr_lin, linestyle="--", linewidth=2,
             label=f"LinearSVC C={best_lin_C} (ROC-AUC = {roc_auc_score(y_test, test_scores_linear):.4f})")
axes[1].plot(fpr_rbf, tpr_rbf, linewidth=2.2,
             label=f"RBF-SVM C={best_C}, γ={best_gamma} (ROC-AUC = {roc_auc_score(y_test, test_scores_rbf):.4f})")
axes[1].plot([0, 1], [0, 1], color="gray", linestyle=":", label="Random Classifier")
axes[1].set_title("Test Set ROC Curve", fontsize=12, fontweight="bold")
axes[1].set_xlabel("False Positive Rate")
axes[1].set_ylabel("True Positive Rate (Recall)")
axes[1].legend(loc="lower right", fontsize=9)
axes[1].grid(True, linestyle="--", alpha=0.4)

plt.tight_layout()
plt.savefig("svm_fraud_test_curves.png", dpi=200)
plt.show()

# Generate 2x2 Confusion Matrices comparing Default vs Validation-Tuned Thresholds
fig, axes = plt.subplots(2, 2, figsize=(10, 8))
configs = [
    (f"LinearSVC C={best_lin_C} (Default t=0)", test_preds_linear),
    (f"LinearSVC C={best_lin_C} (Tuned t={best_lin_thresh:.2f})", test_preds_linear_tuned),
    (f"RBF-SVM C={best_C}, γ={best_gamma} (Default t=0)", test_preds_rbf_default),
    (f"RBF-SVM C={best_C}, γ={best_gamma} (Tuned t={best_threshold:.2f})", test_preds_rbf_tuned),
]

for ax, (title, preds) in zip(axes.ravel(), configs):
    disp = ConfusionMatrixDisplay(confusion_matrix(y_test, preds), display_labels=["Legit (0)", "Fraud (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(title, fontsize=10, fontweight="bold")

plt.tight_layout()
plt.savefig("svm_confusion_matrices.png", dpi=200)
plt.show()
