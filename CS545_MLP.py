import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------
# 1. Activation Functions
# ---------------------------------------------------------
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_derivative(a):
    return a * (1.0 - a)


# ---------------------------------------------------------
# 2. Two-Layer Neural Network Class (Binary / Tabular)
# ---------------------------------------------------------
class TwoLayerNeuralNetwork:
    def __init__(
        self,
        input_dim,
        hidden_dim=64,
        output_dim=2,
        eta=0.002,
        alpha=0.8,
        class_weights=None,
        seed=42,
    ):
        np.random.seed(seed)
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.eta = eta
        self.alpha = alpha
        # Optional dict {0: w0, 1: w1} to penalize missed fraud cases more strongly
        self.class_weights = class_weights if class_weights is not None else {0: 1.0, 1: 1.0}

        scale = 1.0 / np.sqrt(input_dim + 1)
        self.W_hidden = np.random.uniform(-scale, scale, size=(hidden_dim, input_dim + 1))
        self.W_output = np.random.uniform(-0.05, 0.05, size=(output_dim, hidden_dim + 1))

        self.v_hidden = np.zeros_like(self.W_hidden)
        self.v_output = np.zeros_like(self.W_output)

    def forward(self, x):
        x_bias = np.insert(x, 0, 1.0)
        net_h = self.W_hidden @ x_bias
        a_h = sigmoid(net_h)

        a_h_bias = np.insert(a_h, 0, 1.0)
        net_o = self.W_output @ a_h_bias
        a_o = sigmoid(net_o)

        return x_bias, a_h, a_h_bias, a_o

    def train_sgd_momentum(self, X_train, y_train, X_test=None, y_test=None, epochs=25):
        num_samples = X_train.shape[0]
        train_f1_scores = []
        test_f1_scores = []

        for epoch in range(1, epochs + 1):
            indices = np.arange(num_samples)
            np.random.shuffle(indices)

            for idx in indices:
                x = X_train[idx]
                target_class = int(y_train[idx])
                sample_weight = self.class_weights.get(target_class, 1.0)

                t = np.full(self.output_dim, 0.1)
                t[target_class] = 0.9

                x_bias, a_h, a_h_bias, a_o = self.forward(x)

                delta_output = sample_weight * sigmoid_derivative(a_o) * (t - a_o)
                delta_hidden = sigmoid_derivative(a_h) * (self.W_output[:, 1:].T @ delta_output)

                grad_output = np.outer(delta_output, a_h_bias)
                grad_hidden = np.outer(delta_hidden, x_bias)

                self.v_output = self.alpha * self.v_output + self.eta * grad_output
                self.v_hidden = self.alpha * self.v_hidden + self.eta * grad_hidden

                self.W_output += self.v_output
                self.W_hidden += self.v_hidden

            train_metrics = self.evaluate(X_train, y_train)
            train_f1_scores.append(train_metrics["f1"])

            if X_test is not None and y_test is not None:
                test_metrics = self.evaluate(X_test, y_test)
                test_f1_scores.append(test_metrics["f1"])
                print(
                    f"Epoch {epoch:2d}/{epochs} | "
                    f"Train F1: {train_metrics['f1']:.4f} | "
                    f"Test Acc: {test_metrics['acc'] * 100:.2f}% | "
                    f"Test Prec: {test_metrics['precision']:.4f} | "
                    f"Test Rec: {test_metrics['recall']:.4f} | "
                    f"Test F1: {test_metrics['f1']:.4f}"
                )
            else:
                print(f"Epoch {epoch:2d}/{epochs} | Train F1: {train_metrics['f1']:.4f}")

        return train_f1_scores, test_f1_scores

    def predict_proba(self, X):
        probs = []
        for x in X:
            _, _, _, a_o = self.forward(x)
            # Normalize output activations into class probabilities
            total = np.sum(a_o)
            probs.append(a_o / total if total > 0 else np.full(self.output_dim, 1.0 / self.output_dim))
        return np.array(probs)

    def predict(self, X, threshold=None):
        probs = self.predict_proba(X)
        if threshold is not None and self.output_dim == 2:
            return (probs[:, 1] >= threshold).astype(int)
        return np.argmax(probs, axis=1)

    def evaluate(self, X, y, threshold=None):
        probs = self.predict_proba(X)
        preds = self.predict(X, threshold=threshold)
        acc = np.mean(preds == y)
        precision = precision_score(y, preds, zero_division=0)
        recall = recall_score(y, preds, zero_division=0)
        f1 = f1_score(y, preds, zero_division=0)
        roc_auc = roc_auc_score(y, probs[:, 1]) if len(np.unique(y)) > 1 else np.nan
        return {
            "acc": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "roc_auc": roc_auc,
            "preds": preds,
        }


# ---------------------------------------------------------
# 3. Plotting Helpers
# ---------------------------------------------------------
def plot_f1_curves(train_history, test_history, title_suffix=""):
    epochs = range(1, len(train_history) + 1)
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_history, label="Train F1 (Fraud)", color="#111468", linewidth=2)
    plt.plot(epochs, test_history, label="Test F1 (Fraud)", color="#e74c3c", linewidth=2, linestyle="--")
    plt.title(f"Fraud F1 Score Across Epochs ({title_suffix})", fontsize=14, fontweight="bold")
    plt.xlabel("Epochs", fontsize=12)
    plt.ylabel("F1 Score", fontsize=12)
    plt.grid(True, linestyle=":", alpha=0.8)
    plt.legend(fontsize=11)
    plt.tight_layout()
    plt.show()


def plot_fraud_confusion_matrix(y_true, y_pred, title="Confusion Matrix"):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Legit (0)", "Fraud (1)"],
        yticklabels=["Legit (0)", "Fraud (1)"],
    )
    plt.title(title, fontsize=13, fontweight="bold")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------
# 4. Execution Pipeline for Credit Card Fraud Data
# ---------------------------------------------------------
if __name__ == "__main__":
    DATA_PATH = "/content/creditcard.csv"
    TARGET_COL = "Class"

    print("Loading credit card fraud dataset...")
    df = pd.read_csv(DATA_PATH).dropna()

    X = df.drop(columns=[TARGET_COL]).values.astype(np.float64)
    y = df[TARGET_COL].values.astype(int)

    # Stratified split so fraud rate matches in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    # Fit scaler strictly on training features to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Compute inverse-frequency class weights (cap fraud weight to avoid wild gradient steps)
    num_neg = np.sum(y_train == 0)
    num_pos = max(np.sum(y_train == 1), 1)
    fraud_weight = min(num_neg / num_pos, 10.0)
    class_weights = {0: 1.0, 1: fraud_weight}

    print(
        f"Train samples: {len(y_train)} (Fraud: {num_pos}) | "
        f"Test samples: {len(y_test)} (Fraud: {np.sum(y_test == 1)}) | "
        f"Fraud weight: {fraud_weight:.2f}"
    )

    nn = TwoLayerNeuralNetwork(
        input_dim=X_train_scaled.shape[1],
        hidden_dim=32,
        output_dim=2,
        eta=0.002,
        alpha=0.8,
        class_weights=class_weights,
        seed=42,
    )

    train_f1, test_f1 = nn.train_sgd_momentum(
        X_train_scaled, y_train, X_test_scaled, y_test, epochs=25
    )

    final_metrics = nn.evaluate(X_test_scaled, y_test)
    print("\n--- Final Test Evaluation ---")
    print(f"Accuracy : {final_metrics['acc'] * 100:.2f}%")
    print(f"Precision: {final_metrics['precision']:.4f}")
    print(f"Recall   : {final_metrics['recall']:.4f}")
    print(f"F1 Score : {final_metrics['f1']:.4f}")
    print(f"ROC-AUC  : {final_metrics['roc_auc']:.4f}")

    plot_f1_curves(train_f1, test_f1, title_suffix="Credit Card Fraud")
    plot_fraud_confusion_matrix(y_test, final_metrics["preds"])