import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

class DecisionTreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, 
                 value=None, is_leaf=False, categories=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.is_leaf = is_leaf
        self.categories = categories

class DecisionTree:
    def __init__(self, max_depth=10, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def entropy(self, y):
        if len(y) == 0:
            return 0
        counts = np.bincount(y)
        probabilities = counts[counts > 0] / len(y)
        return -np.sum(probabilities * np.log2(probabilities + 1e-10))

    def information_gain(self, parent, left_child, right_child):
        if len(left_child) == 0 or len(right_child) == 0:
            return 0
        weight_left = len(left_child) / len(parent)
        weight_right = len(right_child) / len(parent)
        return self.entropy(parent) - (
            weight_left * self.entropy(left_child) +
            weight_right * self.entropy(right_child)
        )

    def split_numerical(self, X_column, y):
        median = np.median(X_column)
        left_mask = X_column <= median
        right_mask = X_column > median
        gain = self.information_gain(y, y[left_mask], y[right_mask])
        return median, gain

    def find_best_split(self, X, y):
        best_gain, best_feature, best_threshold = -1, None, None
        n_features = X.shape[1]
        for feature_idx in range(n_features):
            X_col = X[:, feature_idx]
            threshold, gain = self.split_numerical(X_col, y)
            if gain > best_gain:
                best_gain, best_feature, best_threshold = gain, feature_idx, threshold
        return best_feature, best_threshold, best_gain

    def build_tree(self, X, y, depth=0):
        n_samples, n_classes = len(y), len(np.unique(y))
        if depth >= self.max_depth or n_samples < self.min_samples_split or n_classes == 1:
            leaf_value = np.argmax(np.bincount(y))
            return DecisionTreeNode(value=leaf_value, is_leaf=True)

        best_feature, best_threshold, best_gain = self.find_best_split(X, y)
        if best_gain <= 0 or best_feature is None:
            leaf_value = np.argmax(np.bincount(y))
            return DecisionTreeNode(value=leaf_value, is_leaf=True)

        left_mask = X[:, best_feature] <= best_threshold
        right_mask = X[:, best_feature] > best_threshold
        left_child = self.build_tree(X[left_mask], y[left_mask], depth + 1)
        right_child = self.build_tree(X[right_mask], y[right_mask], depth + 1)
        return DecisionTreeNode(feature=best_feature, threshold=best_threshold, left=left_child, right=right_child)

    def fit(self, X, y):
        self.root = self.build_tree(X, y)
        return self

    def predict_sample(self, x, node):
        if node.is_leaf:
            return node.value
        if x[node.feature] <= node.threshold:
            return self.predict_sample(x, node.left)
        else:
            return self.predict_sample(x, node.right)

    def predict(self, X):
        return np.array([self.predict_sample(x, self.root) for x in X])

    def score(self, X, y):
        preds = self.predict(X)
        return np.mean(preds == y)

def load_and_preprocess(train_path, val_path, test_path):
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    feature_cols = [c for c in train_df.columns if c != 'result']
    cat_cols = [c for c in feature_cols if train_df[c].dtype == 'object']
    num_cols = [c for c in feature_cols if c not in cat_cols]
    train_enc = pd.get_dummies(train_df, columns=cat_cols)
    val_enc = pd.get_dummies(val_df, columns=cat_cols)
    test_enc = pd.get_dummies(test_df, columns=cat_cols)
    val_enc = val_enc.reindex(columns=train_enc.columns, fill_value=0)
    test_enc = test_enc.reindex(columns=train_enc.columns, fill_value=0)
    X_train = train_enc.drop(columns=['result']).values
    y_train = train_enc['result'].values
    X_val = val_enc.drop(columns=['result']).values
    y_val = val_enc['result'].values
    X_test = test_enc.drop(columns=['result']).values
    y_test = test_enc['result'].values

    return X_train, y_train, X_val, y_val, X_test, y_test

def run_experiment(X_train, y_train, X_val, y_val, X_test, depths):
    results = []
    for depth in depths:
        model = DecisionTree(max_depth=depth)
        model.fit(X_train, y_train)

        train_acc = model.score(X_train, y_train)
        val_acc = model.score(X_val, y_val)
        test_acc = model.score(X_test, y_test)
        results.append((depth, train_acc, val_acc, test_acc))
        print(f"Depth={depth} | Train={train_acc:.4f}, Val={val_acc:.4f}, Test={test_acc:.4f}")

    best_idx = np.argmax([r[2] for r in results])  
    best_depth, _, _, _ = results[best_idx]
    print(f"\nBest depth based on validation accuracy: {best_depth}")

    best_model = DecisionTree(max_depth=best_depth).fit(X_train, y_train)
    preds = best_model.predict(X_test)

    return preds, results, best_depth
if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python b.py <train_data_path> <val_data_path> <test_data_path> <output_folder_path>")
        sys.exit(1)

    train_path = sys.argv[1]
    val_path = sys.argv[2]
    test_path = sys.argv[3]
    output_folder = sys.argv[4]

    os.makedirs(output_folder, exist_ok=True)

    X_train, y_train, X_val, y_val, X_test, y_test = load_and_preprocess(train_path, val_path, test_path)

    depths = [15, 25, 35, 45]
    preds, results, best_depth = run_experiment(X_train, y_train, X_val, y_val, X_test, depths)

    depths_list = [r[0] for r in results]
    train_accs = [r[1] for r in results]
    val_accs = [r[2] for r in results]
    test_accs = [r[3] for r in results]

    plt.figure(figsize=(8, 5))
    plt.plot(depths_list, train_accs, marker='o', label='Train Accuracy')
    plt.plot(depths_list, val_accs, marker='o', label='Validation Accuracy')
    plt.plot(depths_list, test_accs, marker='o', label='Test Accuracy')
    plt.xlabel('Maximum Depth')
    plt.ylabel('Accuracy')
    plt.title('Decision Tree Accuracies vs. Max Depth (One-Hot Encoded)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(output_folder, "accuracy_vs_depth_b.png"))
    plt.close()
    print(f"📊 Accuracy plot saved to: {os.path.join(output_folder, 'accuracy_vs_depth_b.png')}")

    output_csv = os.path.join(output_folder, "result.csv")
    pd.DataFrame({"result": preds}).to_csv(output_csv, index=False)
    print(f"\n✅ Test predictions saved to: {output_csv}")

    print("\n=== Depth Results Summary ===")
    for d, tr, va, te in results:
        print(f"Depth={d:<3} | Train={tr:.3f} | Val={va:.3f} | Test={te:.3f}")
