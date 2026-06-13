import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import math
def entropy(y):
    counts = np.bincount(y)
    probs = counts[counts > 0] / len(y)
    return -np.sum(probs * np.log2(probs))

def information_gain(y, splits):
    H = entropy(y)
    total = len(y)
    weighted_sum = sum((len(subset) / total) * entropy(subset) for subset in splits if len(subset) > 0)
    return H - weighted_sum

class DecisionNode:
    def __init__(self, feature=None, threshold=None, children=None, prediction=None):
        self.feature = feature
        self.threshold = threshold
        self.children = children or {}
        self.prediction = prediction

class DecisionTreeClassifierCustom:
    def __init__(self, max_depth=5):
        self.max_depth = max_depth
        self.root = None

    def fit(self, X, y):
        self.root = self._build_tree(X, y, depth=0)

    def _best_split(self, X, y):
        best_gain = -1
        best_feature, best_threshold, best_split = None, None, None

        for feature in X.columns:
            values = X[feature]

            if np.issubdtype(values.dtype, np.number):
                threshold = np.median(values)
                left_mask, right_mask = values <= threshold, values > threshold
                splits = [y[left_mask], y[right_mask]]
                gain = information_gain(y, splits)
                if gain > best_gain:
                    best_gain, best_feature, best_threshold, best_split = gain, feature, threshold, splits

            else:
                categories = values.unique()
                splits = [y[values == c] for c in categories]
                gain = information_gain(y, splits)
                if gain > best_gain:
                    best_gain, best_feature, best_threshold, best_split = gain, feature, None, splits

        return best_feature, best_threshold, best_split

    def _build_tree(self, X, y, depth):
        if len(set(y)) == 1:
            return DecisionNode(prediction=int(y.iloc[0]))
        if depth >= self.max_depth or X.shape[1] == 0:
            majority = int(Counter(y).most_common(1)[0][0])
            return DecisionNode(prediction=majority)

        feature, threshold, split = self._best_split(X, y)
        if feature is None:
            majority = int(Counter(y).most_common(1)[0][0])
            return DecisionNode(prediction=majority)

        node = DecisionNode(feature=feature, threshold=threshold)

        if threshold is not None:  
            left_mask = X[feature] <= threshold
            right_mask = X[feature] > threshold
            node.children["left"] = self._build_tree(X[left_mask], y[left_mask], depth + 1)
            node.children["right"] = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        else:  
            for cat in X[feature].unique():
                X_sub, y_sub = X[X[feature] == cat], y[X[feature] == cat]
                node.children[cat] = self._build_tree(X_sub, y_sub, depth + 1)

        return node

    def _predict_one(self, x, node):
        if node.prediction is not None:
            return node.prediction

        val = x[node.feature]
        if node.threshold is not None:  
            branch = "left" if val <= node.threshold else "right"
            return self._predict_one(x, node.children[branch])
        else:  
            if val in node.children:
                return self._predict_one(x, node.children[val])
            else:
                preds = [child.prediction for child in node.children.values() if child.prediction is not None]
                return Counter(preds).most_common(1)[0][0] if preds else 0
    def predict(self, X):
        return np.array([self._predict_one(x, self.root) for _, x in X.iterrows()])

    def count_nodes(self, node=None):
        if node is None:
            node = self.root
        count = 1
        for child in node.children.values():
            count += self.count_nodes(child)
        return count

def main():
    if len(sys.argv) != 5:
        print("Usage: python a.py <train_data_path> <val_data_path> <test_data_path> <output_folder_path>")
        sys.exit(1)

    train_path, val_path, test_path, out_dir = sys.argv[1:5]
    os.makedirs(out_dir, exist_ok=True)
    train = pd.read_csv(train_path)
    val = pd.read_csv(val_path)
    test = pd.read_csv(test_path)
    for df in [train, val, test]:
        if "Unnamed" in df.columns[0]:
            df.drop(df.columns[0], axis=1, inplace=True)
    X_train, y_train = train.drop("result", axis=1), train["result"]
    X_val, y_val = val.drop("result", axis=1), val["result"]
    X_test, y_test = test.drop("result", axis=1), test["result"]
    depths = [5, 10, 15, 20]
    train_acc, val_acc, test_acc, tree_sizes = [], [], [], []
    for d in depths:
        tree = DecisionTreeClassifierCustom(max_depth=d)
        tree.fit(X_train, y_train)
        y_pred_train = tree.predict(X_train)
        y_pred_val = tree.predict(X_val)
        y_pred_test = tree.predict(X_test)
        acc_train = np.mean(y_pred_train == y_train)
        acc_val = np.mean(y_pred_val == y_val)
        acc_test = np.mean(y_pred_test == y_test)
        size = tree.count_nodes()
        train_acc.append(acc_train)
        val_acc.append(acc_val)
        test_acc.append(acc_test)
        tree_sizes.append(size)
        print(f"Depth {d}: Train Acc = {acc_train:.3f}, Val Acc = {acc_val:.3f}, Test Acc = {acc_test:.3f}, Tree Size = {size}")

    plt.figure(figsize=(8, 5))
    plt.plot(depths, train_acc, marker='o', label='Train Accuracy')
    plt.plot(depths, val_acc, marker='x', label='Validation Accuracy')
    plt.plot(depths, test_acc, marker='s', label='Test Accuracy')
    plt.xlabel("Maximum Tree Depth")
    plt.ylabel("Accuracy")
    plt.title("Train, Val, Test Accuracy vs Tree Depth")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "accuracy_vs_depth.png"))
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(depths, tree_sizes, marker='^', color='purple')
    plt.xlabel("Maximum Tree Depth")
    plt.ylabel("Number of Nodes (Tree Size)")
    plt.title("Tree Size vs Depth")
    plt.grid(True)
    plt.savefig(os.path.join(out_dir, "tree_size_vs_depth.png"))
    plt.close()

    best_depth = depths[np.argmax(val_acc)]
    print(f"\nBest Depth based on validation accuracy = {best_depth}")
    X_train_full = pd.concat([X_train, X_val])
    y_train_full = pd.concat([y_train, y_val])
    best_tree = DecisionTreeClassifierCustom(max_depth=best_depth)
    best_tree.fit(X_train_full, y_train_full)
    y_pred_test_final = best_tree.predict(X_test)
    out_csv_path = os.path.join(out_dir, "result.csv")
    pd.DataFrame({"result": y_pred_test_final}).to_csv(out_csv_path, index=False)
    print(f"Saved test predictions to: {out_csv_path}")


if __name__ == "__main__":
    main()
