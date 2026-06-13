import sys
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import math

# --- Decision Tree Node ---
class DecisionNode:
    def __init__(self, feature=None, threshold=None, children=None, prediction=None):
        self.feature = feature
        self.threshold = threshold
        self.children = children or {}
        self.prediction = prediction


# --- Decision Tree Classifier ---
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

            # Continuous feature
            if np.issubdtype(values.dtype, np.number):
                threshold = np.median(values)
                left_mask, right_mask = values <= threshold, values > threshold
                splits = [y[left_mask], y[right_mask]]
                gain = information_gain(y, splits)
                if gain > best_gain:
                    best_gain, best_feature, best_threshold, best_split = gain, feature, threshold, splits

            # Categorical feature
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

        if threshold is not None:  # continuous
            left_mask = X[feature] <= threshold
            right_mask = X[feature] > threshold
            node.children["left"] = self._build_tree(X[left_mask], y[left_mask], depth + 1)
            node.children["right"] = self._build_tree(X[right_mask], y[right_mask], depth + 1)
        else:  # categorical
            for cat in X[feature].unique():
                X_sub, y_sub = X[X[feature] == cat], y[X[feature] == cat]
                node.children[cat] = self._build_tree(X_sub, y_sub, depth + 1)

        return node

    def _predict_one(self, x, node):
        if node.prediction is not None:
            return node.prediction

        val = x[node.feature]
        if node.threshold is not None:  # numeric
            branch = "left" if val <= node.threshold else "right"
            return self._predict_one(x, node.children[branch])
        else:  # categorical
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