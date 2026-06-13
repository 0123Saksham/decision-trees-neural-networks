import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt 
from collections import Counter 
from typing import Optional, Union, List, Tuple 
import copy
import os
import sys
class DecisionTreeNode:
    def __init__(self, feature=None, threshold=None, left=None, right=None, 
                 value=None, is_leaf=False, node_id=None, sample_indices=None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value            
        self.is_leaf = is_leaf
        self.node_id = node_id
        self.sample_indices = sample_indices 


class DecisionTreeGini:
    def __init__(self, max_depth=10, min_samples_split=2, criterion='gini'):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.criterion = criterion  
        self.root = None
        self.node_counter = 0
        self.pruning_history = []
        self.X_train = None
        self.y_train = None

    def gini_impurity(self, y):
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y)
        probs = counts / len(y)
        return 1.0 - np.sum(probs ** 2)

    def entropy(self, y):
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y)
        probs = counts[counts > 0] / len(y)
        return -np.sum(probs * np.log2(probs + 1e-10))

    def impurity(self, y):
        return self.gini_impurity(y) if self.criterion == 'gini' else self.entropy(y)

    def information_gain(self, parent_y, left_y, right_y):
        if len(left_y) == 0 or len(right_y) == 0:
            return 0.0
        w_left = len(left_y) / len(parent_y)
        w_right = len(right_y) / len(parent_y)
        return self.impurity(parent_y) - (w_left * self.impurity(left_y) + w_right * self.impurity(right_y))

    def build_tree(self, indices: np.ndarray, depth: int = 0) -> DecisionTreeNode:
        """Build tree using indices into self.X_train / self.y_train.
           Stores majority class and sample indices in each node."""
        self.node_counter += 1
        node_id = self.node_counter

        X_sub = self.X_train[indices]
        y_sub = self.y_train[indices]
        n_samples = len(indices)
        n_classes = len(np.unique(y_sub)) if n_samples > 0 else 0
        majority = int(np.argmax(np.bincount(y_sub))) if n_samples > 0 else 0
        if depth >= self.max_depth or n_samples < self.min_samples_split or n_classes <= 1:
            return DecisionTreeNode(value=majority, is_leaf=True, node_id=node_id, sample_indices=indices)

        best_gain = -np.inf
        best_feat = None
        best_thr = None

        n_features = self.X_train.shape[1]
        for feat in range(n_features):
            col_vals = X_sub[:, feat]
            if col_vals.size == 0:
                continue
            thr = np.median(col_vals)
            left_mask = col_vals <= thr
            right_mask = ~left_mask
            if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                continue
            left_y = y_sub[left_mask]
            right_y = y_sub[right_mask]
            gain = self.information_gain(y_sub, left_y, right_y)
            if gain > best_gain:
                best_gain = gain
                best_feat = feat
                best_thr = thr

        if best_feat is None or best_gain <= 0:
            return DecisionTreeNode(value=majority, is_leaf=True, node_id=node_id, sample_indices=indices)

        node = DecisionTreeNode(feature=best_feat, threshold=best_thr,
                                value=majority, is_leaf=False, node_id=node_id,
                                sample_indices=indices)
        feat_vals_global = self.X_train[indices, best_feat]
        left_idx = indices[feat_vals_global <= best_thr]
        right_idx = indices[feat_vals_global > best_thr]
        node.left = self.build_tree(left_idx, depth + 1)
        node.right = self.build_tree(right_idx, depth + 1)
        return node

    def fit(self, X: np.ndarray, y: np.ndarray):
        """Fit tree; store training arrays for index-based building"""
        self.node_counter = 0
        self.X_train = X.copy()
        self.y_train = y.copy().astype(int)
        all_idx = np.arange(len(y))
        self.root = self.build_tree(all_idx, depth=0)
        return self

    def predict_sample(self, x, node: DecisionTreeNode):
        if node is None:
            return 0
        if node.is_leaf:
            return int(node.value)
        if node.left is None and node.right is None:
            return int(node.value)
        if x[node.feature] <= node.threshold:
            return self.predict_sample(x, node.left)
        else:
            return self.predict_sample(x, node.right)

    def predict(self, X: np.ndarray):
        preds = np.empty(len(X), dtype=int)
        for i in range(len(X)):
            preds[i] = self.predict_sample(X[i], self.root)
        return preds

    def score(self, X: np.ndarray, y: np.ndarray):
        preds = self.predict(X)
        return np.mean(preds == y)

    def count_nodes(self, node: DecisionTreeNode = None) -> int:
        if node is None:
            node = self.root
        if node is None:
            return 0
        if node.is_leaf:
            return 1
        return 1 + self.count_nodes(node.left) + self.count_nodes(node.right)

    def get_all_internal_nodes(self, node: DecisionTreeNode = None, nodes_list: List[DecisionTreeNode] = None):
        if nodes_list is None:
            nodes_list = []
        if node is None:
            node = self.root
        if node is None:
            return nodes_list
        if not node.is_leaf:
            nodes_list.append(node)
            if node.left is not None:
                self.get_all_internal_nodes(node.left, nodes_list)
            if node.right is not None:
                self.get_all_internal_nodes(node.right, nodes_list)
        return nodes_list

    def _collect_indices_map(self, X_val: np.ndarray):
        """Traverse validation set once and collect node_id -> val_indices that reach the node"""
        val_map = {}
        n_val = len(X_val)

        def recurse(node: DecisionTreeNode, indices: np.ndarray):
            if node is None:
                return
            val_map[node.node_id] = indices
            if node.is_leaf:
                return
            if indices.size == 0:
                if node.left is not None:
                    val_map[node.left.node_id] = np.array([], dtype=int)
                if node.right is not None:
                    val_map[node.right.node_id] = np.array([], dtype=int)
                return
            feat = node.feature
            thr = node.threshold
            vals = X_val[indices, feat]
            left_mask = vals <= thr
            right_mask = ~left_mask
            left_indices = indices[left_mask]
            right_indices = indices[right_mask]
            if node.left is not None:
                recurse(node.left, left_indices)
            if node.right is not None:
                recurse(node.right, right_indices)

        all_idx = np.arange(n_val)
        recurse(self.root, all_idx)
        return val_map

    def post_prune(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
                   X_test: np.ndarray = None, y_test: np.ndarray = None):
        """
        Greedy post-pruning using validation set. Optionally track test accuracy if X_test/y_test provided.
        Returns pruning_history: list of dicts with keys: num_nodes, train_acc, val_acc, (optional) test_acc
        """
        print("\nPOST-PRUNING (Gini/Entropy) - efficient version")
        current_val_preds = self.predict(X_val)
        current_train_preds = self.predict(X_train)
        current_test_preds = self.predict(X_test) if (X_test is not None) else None

        current_nodes = self.count_nodes()
        current_train_acc = np.mean(current_train_preds == y_train)
        current_val_acc = np.mean(current_val_preds == y_val)
        current_test_acc = np.mean(current_test_preds == y_test) if current_test_preds is not None else None

        history = [{
            'num_nodes': current_nodes,
            'train_acc': current_train_acc,
            'val_acc': current_val_acc,
            'test_acc': current_test_acc
        }]

        iteration = 0
        while True:
            iteration += 1
            val_map = self._collect_indices_map(X_val)
            internal_nodes = self.get_all_internal_nodes()

            best_delta = 0
            best_node = None

            for node in internal_nodes:
                val_idx = val_map.get(node.node_id, np.array([], dtype=int))
                if val_idx.size == 0:
                    continue
                curr_correct = np.sum(current_val_preds[val_idx] == y_val[val_idx])
                majority = int(node.value) if node.value is not None else 0
                new_correct = np.sum(y_val[val_idx] == majority)
                delta = new_correct - curr_correct
                if delta > best_delta:
                    best_delta = delta
                    best_node = node

            if best_node is None or best_delta <= 0:
                break

            val_map = self._collect_indices_map(X_val)  # recompute to be safe before applying
            val_idx = val_map.get(best_node.node_id, np.array([], dtype=int))
            train_idx = best_node.sample_indices if best_node.sample_indices is not None else np.array([], dtype=int)

            majority = int(best_node.value) if best_node.value is not None else 0

            best_node.is_leaf = True
            best_node.left = None
            best_node.right = None
            best_node.feature = None
            best_node.threshold = None
            best_node.value = majority

            if train_idx.size > 0:
                current_train_preds[train_idx] = majority
            if val_idx.size > 0:
                current_val_preds[val_idx] = majority
            if current_test_preds is not None:
                def _collect_test_indices(node_target):
                    n_test = len(X_test)
                    test_map = {}
                    def recurse2(node, indices):
                        if node is None:
                            return
                        test_map[node.node_id] = indices
                        if node.is_leaf:
                            return
                        if indices.size == 0:
                            if node.left is not None:
                                test_map[node.left.node_id] = np.array([], dtype=int)
                            if node.right is not None:
                                test_map[node.right.node_id] = np.array([], dtype=int)
                            return
                        feat = node.feature
                        thr = node.threshold
                        vals = X_test[indices, feat]
                        left_mask = vals <= thr
                        right_mask = ~left_mask
                        if node.left is not None:
                            recurse2(node.left, indices[left_mask])
                        if node.right is not None:
                            recurse2(node.right, indices[right_mask])
                    recurse2(self.root, np.arange(n_test))
                    return test_map.get(node_target.node_id, np.array([], dtype=int))
                test_idx = _collect_test_indices(best_node)
                if test_idx.size > 0:
                    current_test_preds[test_idx] = majority

            current_nodes = self.count_nodes()
            current_train_acc = np.mean(current_train_preds == y_train)
            current_val_acc = np.mean(current_val_preds == y_val)
            current_test_acc = (np.mean(current_test_preds == y_test) if current_test_preds is not None else None)

            history.append({
                'num_nodes': current_nodes,
                'train_acc': current_train_acc,
                'val_acc': current_val_acc,
                'test_acc': current_test_acc
            })

            print(f"Iteration {iteration}: pruned node {best_node.node_id}, nodes={current_nodes}, "
                  f"train_acc={current_train_acc:.4f}, val_acc={current_val_acc:.4f}"
                  + (f", test_acc={current_test_acc:.4f}" if current_test_acc is not None else ""))

            if iteration > 10000:
                print("Iteration cap reached, stopping pruning.")
                break

        self.pruning_history = history
        return history

    
    def _find_node_by_id(self, node, node_id):
        """Find a node by its ID"""
        if node is None:
            return None
        if node.node_id == node_id:
            return node
        
        left_result = self._find_node_by_id(node.left, node_id)
        if left_result:
            return left_result
        
        return self._find_node_by_id(node.right, node_id)
    
    def _convert_to_leaf(self, node, X, y):
        """Convert node to leaf with majority class"""
        if node is None or node.is_leaf:
            return
        
        if len(y) > 0:
            majority_class = np.argmax(np.bincount(y))
        else:
            majority_class = 0
        
        node.is_leaf = True
        node.value = majority_class
        node.left = None
        node.right = None


def one_hot_encode_data(train_df, val_df, test_df, categorical_threshold=2):
    """Apply one-hot encoding to categorical features"""
    
    feature_cols = [col for col in train_df.columns if col != 'result']
    
    cols_to_encode = []
    for col in feature_cols:
        if train_df[col].dtype == 'object':
            n_unique = train_df[col].nunique()
            if n_unique > categorical_threshold:
                cols_to_encode.append(col)
    
    train_encoded = train_df.copy()
    val_encoded = val_df.copy()
    test_encoded = test_df.copy()
    
    for col in cols_to_encode:
        unique_values = sorted(train_df[col].unique())
        
        for value in unique_values:
            new_col_name = f"{col}_{value}"
            train_encoded[new_col_name] = (train_df[col] == value).astype(int)
            val_encoded[new_col_name] = (val_df[col] == value).astype(int)
            test_encoded[new_col_name] = (test_df[col] == value).astype(int)
        
        train_encoded = train_encoded.drop(columns=[col])
        val_encoded = val_encoded.drop(columns=[col])
        test_encoded = test_encoded.drop(columns=[col])
    
    final_feature_cols = [col for col in train_encoded.columns if col != 'result']
    
    return train_encoded, val_encoded, test_encoded, final_feature_cols


def load_data(train_path, val_path, test_path):
    """Load and preprocess data"""
    
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    
    train_encoded, val_encoded, test_encoded, feature_cols = one_hot_encode_data(
        train_df, val_df, test_df
    )
    
    X_train = train_encoded[feature_cols].values.astype(float)
    y_train = train_encoded['result'].values.astype(int)
    
    X_val = val_encoded[feature_cols].values.astype(float)
    y_val = val_encoded['result'].values.astype(int)
    
    X_test = test_encoded[feature_cols].values.astype(float)
    y_test = test_encoded['result'].values.astype(int)
    
    return X_train, y_train, X_val, y_val, X_test, y_test

def experiment_with_criterion(X_train, y_train, X_val, y_val, X_test, y_test, 
                              depths, criterion='gini'):
    """
    Train trees with specified criterion, apply post-pruning.
    Returns: (all_results, last_pruned_tree)
    """

    all_results = {}
    last_tree = None  # to store the final pruned tree for the last depth

    criterion_name = "GINI IMPURITY" if criterion == 'gini' else "ENTROPY (INFORMATION GAIN)"
    
    print("\n" + "="*70)
    print(f"EXPERIMENTS WITH {criterion_name}")
    print("="*70)
    
    for depth in depths:
        print(f"\n{'='*70}")
        print(f"MAX_DEPTH = {depth} | CRITERION = {criterion.upper()}")
        print(f"{'='*70}")
        
        # Train full tree
        print(f"\nTraining full tree...")
        dt = DecisionTreeGini(max_depth=depth, min_samples_split=2, criterion=criterion)
        dt.fit(X_train, y_train)
        
        initial_nodes = dt.count_nodes()
        initial_train = dt.score(X_train, y_train)
        initial_val = dt.score(X_val, y_val)
        initial_test = dt.score(X_test, y_test)
        
        print(f"Full tree: {initial_nodes} nodes")
        print(f"  Train: {initial_train:.4f} | Val: {initial_val:.4f} | Test: {initial_test:.4f}")
        
        # Perform post-pruning
        print(f"\nPost-pruning...")
        pruning_history = dt.post_prune(X_train, y_train, X_val, y_val)
        
        # Add test accuracies at each pruning step
        for record in pruning_history:
            record['test_acc'] = dt.score(X_test, y_test)
        
        all_results[depth] = pruning_history
        
        print(f"\nPruning complete!")
        print(f"  Initial: {pruning_history[0]['num_nodes']} nodes, "
              f"Val: {pruning_history[0]['val_acc']:.4f}, Test: {pruning_history[0]['test_acc']:.4f}")
        print(f"  Final:   {pruning_history[-1]['num_nodes']} nodes, "
              f"Val: {pruning_history[-1]['val_acc']:.4f}, Test: {pruning_history[-1]['test_acc']:.4f}")
        
        last_tree = dt  # store this as the latest trained and pruned tree
    
    # Return all pruning results + the last pruned tree
    return all_results, last_tree

def plot_gini_vs_entropy_comparison(results_entropy, results_gini, depths):
    """
    Create comprehensive comparison plots between Entropy and Gini criteria
    """
    
    n_depths = len(depths)
    
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    
    for idx, depth in enumerate(depths):
        ax_entropy = axes[0, idx]
        history_entropy = results_entropy[depth]
        
        nodes_e = [h['num_nodes'] for h in history_entropy]
        train_e = [h['train_acc'] for h in history_entropy]
        val_e = [h['val_acc'] for h in history_entropy]
        test_e = [h['test_acc'] for h in history_entropy]
        
        ax_entropy.plot(nodes_e, train_e, 'b-o', linewidth=2, markersize=5, label='Train')
        ax_entropy.plot(nodes_e, val_e, 'g-s', linewidth=2, markersize=5, label='Val')
        ax_entropy.plot(nodes_e, test_e, 'r-^', linewidth=2, markersize=5, label='Test')
        ax_entropy.set_title(f'Entropy | Depth={depth}', fontsize=11, fontweight='bold')
        ax_entropy.set_xlabel('Nodes', fontsize=10)
        ax_entropy.set_ylabel('Accuracy', fontsize=10)
        ax_entropy.legend(fontsize=8)
        ax_entropy.grid(True, alpha=0.3)
        ax_entropy.invert_xaxis()
        
        ax_gini = axes[1, idx]
        history_gini = results_gini[depth]
        
        nodes_g = [h['num_nodes'] for h in history_gini]
        train_g = [h['train_acc'] for h in history_gini]
        val_g = [h['val_acc'] for h in history_gini]
        test_g = [h['test_acc'] for h in history_gini]
        
        ax_gini.plot(nodes_g, train_g, 'b-o', linewidth=2, markersize=5, label='Train')
        ax_gini.plot(nodes_g, val_g, 'g-s', linewidth=2, markersize=5, label='Val')
        ax_gini.plot(nodes_g, test_g, 'r-^', linewidth=2, markersize=5, label='Test')
        ax_gini.set_title(f'Gini | Depth={depth}', fontsize=11, fontweight='bold')
        ax_gini.set_xlabel('Nodes', fontsize=10)
        ax_gini.set_ylabel('Accuracy', fontsize=10)
        ax_gini.legend(fontsize=8)
        ax_gini.grid(True, alpha=0.3)
        ax_gini.invert_xaxis()
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'gini_vs_entropy_pruning.png'), dpi=300, bbox_inches='tight')

    print(f"\n📊 Gini vs Entropy comparison plot saved!")
    plt.show()
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    axes = axes.flatten()
    
    for idx, depth in enumerate(depths):
        ax = axes[idx]
        
        history_e = results_entropy[depth]
        nodes_e = [h['num_nodes'] for h in history_e]
        test_e = [h['test_acc'] for h in history_e]
        
        history_g = results_gini[depth]
        nodes_g = [h['num_nodes'] for h in history_g]
        test_g = [h['test_acc'] for h in history_g]
        
        ax.plot(nodes_e, test_e, 'b-o', linewidth=2.5, markersize=7, 
                label='Entropy (Info Gain)', alpha=0.7)
        ax.plot(nodes_g, test_g, 'r-s', linewidth=2.5, markersize=7, 
                label='Gini Impurity', alpha=0.7)
        
        ax.set_title(f'Test Accuracy Comparison | Max Depth = {depth}', 
                    fontsize=12, fontweight='bold')
        ax.set_xlabel('Number of Nodes', fontsize=11)
        ax.set_ylabel('Test Accuracy', fontsize=11)
        ax.legend(fontsize=10, loc='best')
        ax.grid(True, alpha=0.3)
        ax.invert_xaxis()
        
        final_diff = test_g[-1] - test_e[-1]
        ax.text(0.05, 0.95, f'Final Δ: {final_diff:+.4f}', 
               transform=ax.transAxes, fontsize=10,
               verticalalignment='top', bbox=dict(boxstyle='round', 
               facecolor='wheat', alpha=0.5))
    OUT_DIR = os.environ.get('OUTPUT_DIR', '/kaggle/working')
    os.makedirs(OUT_DIR, exist_ok=True)   
    print(f"Plots will be saved to: {OUT_DIR}")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'test_accuracy_comparison.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    ax1 = axes[0]
    x_pos = np.arange(len(depths))
    width = 0.35
    
    final_test_e = [results_entropy[d][-1]['test_acc'] for d in depths]
    final_test_g = [results_gini[d][-1]['test_acc'] for d in depths]
    
    ax1.bar(x_pos - width/2, final_test_e, width, label='Entropy', 
            color='skyblue', edgecolor='black')
    ax1.bar(x_pos + width/2, final_test_g, width, label='Gini', 
            color='lightcoral', edgecolor='black')
    ax1.set_xlabel('Maximum Depth', fontsize=12)
    ax1.set_ylabel('Final Test Accuracy', fontsize=12)
    ax1.set_title('Final Test Accuracy After Pruning', fontsize=13, fontweight='bold')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(depths)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3, axis='y')
    
    for i in range(len(depths)):
        ax1.text(i - width/2, final_test_e[i], f'{final_test_e[i]:.3f}', 
                ha='center', va='bottom', fontsize=9)
        ax1.text(i + width/2, final_test_g[i], f'{final_test_g[i]:.3f}', 
                ha='center', va='bottom', fontsize=9)
    
    ax2 = axes[1]
    
    initial_nodes_e = [results_entropy[d][0]['num_nodes'] for d in depths]
    final_nodes_e = [results_entropy[d][-1]['num_nodes'] for d in depths]
    reduction_e = [(initial_nodes_e[i] - final_nodes_e[i]) / initial_nodes_e[i] * 100 
                   for i in range(len(depths))]
    
    initial_nodes_g = [results_gini[d][0]['num_nodes'] for d in depths]
    final_nodes_g = [results_gini[d][-1]['num_nodes'] for d in depths]
    reduction_g = [(initial_nodes_g[i] - final_nodes_g[i]) / initial_nodes_g[i] * 100 
                   for i in range(len(depths))]
    
    ax2.plot(depths, reduction_e, 'bo-', linewidth=2, markersize=8, label='Entropy')
    ax2.plot(depths, reduction_g, 'rs-', linewidth=2, markersize=8, label='Gini')
    ax2.set_xlabel('Maximum Depth', fontsize=12)
    ax2.set_ylabel('Node Reduction (%)', fontsize=12)
    ax2.set_title('Pruning Efficiency', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(depths)
    
    ax3 = axes[2]
    
    initial_test_e = [results_entropy[d][0]['test_acc'] for d in depths]
    improvement_e = [(final_test_e[i] - initial_test_e[i]) * 100 for i in range(len(depths))]
    
    initial_test_g = [results_gini[d][0]['test_acc'] for d in depths]
    improvement_g = [(final_test_g[i] - initial_test_g[i]) * 100 for i in range(len(depths))]
    
    ax3.bar(x_pos - width/2, improvement_e, width, label='Entropy', 
            color='lightblue', edgecolor='black')
    ax3.bar(x_pos + width/2, improvement_g, width, label='Gini', 
            color='salmon', edgecolor='black')
    ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax3.set_xlabel('Maximum Depth', fontsize=12)
    ax3.set_ylabel('Test Accuracy Improvement (%)', fontsize=12)
    ax3.set_title('Improvement from Pruning', fontsize=13, fontweight='bold')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(depths)
    ax3.legend(fontsize=11)
    ax3.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'summary_statistics.png'), dpi=300, bbox_inches='tight')
    plt.show()


def print_comparison_analysis(results_entropy, results_gini, depths):
    
    print("\n" + "="*70)
    print("DETAILED COMPARISON: ENTROPY vs GINI IMPURITY")
    print("="*70)
    
    for depth in depths:
        print(f"\n{'='*70}")
        print(f"MAX DEPTH = {depth}")
        print(f"{'='*70}")
        
        entropy_hist = results_entropy[depth]
        gini_hist = results_gini[depth]
        
        print(f"\n{'Metric':<25} {'Entropy':<20} {'Gini':<20} {'Difference':<15}")
        print("-" * 80)
        
        e_init_nodes = entropy_hist[0]['num_nodes']
        g_init_nodes = gini_hist[0]['num_nodes']
        print(f"{'Initial Nodes':<25} {e_init_nodes:<20} {g_init_nodes:<20} "
              f"{g_init_nodes - e_init_nodes:<15}")
        
        e_final_nodes = entropy_hist[-1]['num_nodes']
        g_final_nodes = gini_hist[-1]['num_nodes']
        print(f"{'Final Nodes':<25} {e_final_nodes:<20} {g_final_nodes:<20} "
              f"{g_final_nodes - e_final_nodes:<15}")
        
        e_reduction = (e_init_nodes - e_final_nodes) / e_init_nodes * 100
        g_reduction = (g_init_nodes - g_final_nodes) / g_init_nodes * 100
        print(f"{'Node Reduction (%)':<25} {e_reduction:<20.2f} {g_reduction:<20.2f} "
              f"{g_reduction - e_reduction:<15.2f}")
        
        print()
        
        e_init_test = entropy_hist[0]['test_acc']
        g_init_test = gini_hist[0]['test_acc']
        print(f"{'Initial Test Acc':<25} {e_init_test:<20.4f} {g_init_test:<20.4f} "
              f"{g_init_test - e_init_test:<15.4f}")
        
        e_final_test = entropy_hist[-1]['test_acc']
        g_final_test = gini_hist[-1]['test_acc']
        print(f"{'Final Test Acc':<25} {e_final_test:<20.4f} {g_final_test:<20.4f} "
              f"{g_final_test - e_final_test:<15.4f}")
        
        e_improvement = (e_final_test - e_init_test) * 100
        g_improvement = (g_final_test - g_init_test) * 100
        print(f"{'Test Acc Improvement (%)':<25} {e_improvement:<20.2f} {g_improvement:<20.2f} "
              f"{g_improvement - e_improvement:<15.2f}")
        
        print()
        
        e_best_val = max([h['val_acc'] for h in entropy_hist])
        g_best_val = max([h['val_acc'] for h in gini_hist])
        print(f"{'Best Val Acc':<25} {e_best_val:<20.4f} {g_best_val:<20.4f} "
              f"{g_best_val - e_best_val:<15.4f}")
    
    print("\n" + "="*70)
    avg_init_entropy = np.mean([results_entropy[d][0]['num_nodes'] for d in depths])
    avg_init_gini = np.mean([results_gini[d][0]['num_nodes'] for d in depths])
    print(f"   • Average initial tree size (Entropy): {avg_init_entropy:.1f} nodes")
    print(f"   • Average initial tree size (Gini):    {avg_init_gini:.1f} nodes")
    
    if avg_init_gini > avg_init_entropy:
        print(f"   → Gini tends to create slightly larger initial trees")
    elif avg_init_entropy > avg_init_gini:
        print(f"   → Entropy tends to create slightly larger initial trees")
    else:
        print(f"   → Similar initial tree sizes")
        
    avg_reduction_entropy = np.mean([(results_entropy[d][0]['num_nodes'] - 
                                     results_entropy[d][-1]['num_nodes']) / 
                                    results_entropy[d][0]['num_nodes'] * 100 
                                    for d in depths])
    avg_reduction_gini = np.mean([(results_gini[d][0]['num_nodes'] - 
                                  results_gini[d][-1]['num_nodes']) / 
                                 results_gini[d][0]['num_nodes'] * 100 
                                 for d in depths])
    
    print(f"   • Average node reduction (Entropy): {avg_reduction_entropy:.1f}%")
    print(f"   • Average node reduction (Gini):    {avg_reduction_gini:.1f}%")
    
    
    avg_final_test_entropy = np.mean([results_entropy[d][-1]['test_acc'] for d in depths])
    avg_final_test_gini = np.mean([results_gini[d][-1]['test_acc'] for d in depths])
    
    print(f"   • Average final test accuracy (Entropy): {avg_final_test_entropy:.4f}")
    print(f"   • Average final test accuracy (Gini):    {avg_final_test_gini:.4f}")
    print(f"   • Difference: {abs(avg_final_test_gini - avg_final_test_entropy):.4f}")
    
    if abs(avg_final_test_gini - avg_final_test_entropy) < 0.01:
        print(f"   → Very similar final performance (< 1% difference)")
        
    winner = "Gini" if avg_final_test_gini > avg_final_test_entropy else "Entropy"
    diff_pct = abs(avg_final_test_gini - avg_final_test_entropy) * 100
    
    print(f"   • For this cricket prediction dataset:")
    print(f"     - {winner} performs marginally better")
    print(f"     - Difference: {diff_pct:.2f}%")
    print(f"     - Both are viable choices")
    


def main():
    
    print("\n" + "="*70)
    print("PART (D): GINI IMPURITY vs ENTROPY COMPARISON")
    print("="*70)
    
    # File paths
    if len(sys.argv) != 5:
        print("Usage: python c.py <train_data_path> <val_data_path> <test_data_path> <output_folder_path>")
        sys.exit(1)
    train_path, val_path, test_path, output_folder = sys.argv[1:5]
    os.makedirs(output_folder, exist_ok=True)
    print("\nLoading data...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(
        train_path, val_path, test_path
    )
    print(f"Data loaded: {len(X_train)} train, {len(X_val)} val, {len(X_test)} test samples")
    
    depths = [35]
    
    # Experiment with Entropy (from Part c)
    # print("\n" + "="*70)
    # print("RUNNING EXPERIMENTS WITH ENTROPY (INFORMATION GAIN)")
    # print("="*70)
    # results_entropy = experiment_with_criterion(
    #     X_train, y_train, X_val, y_val, X_test, y_test, depths, criterion='entropy'
    # )
    
    print("\n" + "="*70)
    print("RUNNING EXPERIMENTS WITH GINI IMPURITY")
    print("="*70)

    results_gini, pruned_tree = experiment_with_criterion(
        X_train, y_train, X_val, y_val, X_test, y_test, depths, criterion='gini'
    )

    preds = pruned_tree.predict(X_test)
    out_csv = os.path.join(output_folder, "result.csv")
    pd.DataFrame({"result": preds}).to_csv(out_csv, index=False)
    print(f"\n✅ Saved test predictions (pruned tree, depth={depths[-1]}) to: {out_csv}")


    # Plot comparisons
    # plot_gini_vs_entropy_comparison(results_entropy, results_gini, depths)
    
    # Print analysis
    # print_comparison_analysis(results_entropy, results_gini, depths)
    
    print("\n" + "="*70)
    print("PART (D) COMPLETED!")
    print("="*70)
    print("\n📊 Generated plots:")
    print("  1. gini_vs_entropy_pruning.png - Side-by-side comparison")
    print("  2. test_accuracy_comparison.png - Direct test accuracy comparison")
    print("  3. summary_statistics.png - Summary statistics")


if __name__ == "__main__":
    main()