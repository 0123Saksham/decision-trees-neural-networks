import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
import copy

class DecisionTreeNode:
    """Node class for Decision Tree"""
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


class DecisionTreeWithPruning:
    """Decision Tree Classifier with efficient Post-Pruning capability"""
    
    def __init__(self, max_depth=10, min_samples_split=2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None
        self.node_counter = 0
        self.pruning_history = []
        self.X_train = None
        self.y_train = None

    def entropy(self, y):
        if len(y) == 0:
            return 0.0
        counts = np.bincount(y)
        probs = counts[counts > 0] / len(y)
        return -np.sum(probs * np.log2(probs + 1e-10))

    def information_gain(self, parent_y, left_y, right_y):
        if len(left_y) == 0 or len(right_y) == 0:
            return 0.0
        w_left = len(left_y) / len(parent_y)
        w_right = len(right_y) / len(parent_y)
        return self.entropy(parent_y) - (w_left * self.entropy(left_y) + w_right * self.entropy(right_y))

    def build_tree(self, indices: np.ndarray, depth: int = 0) -> DecisionTreeNode:
        self.node_counter += 1
        current_node_id = self.node_counter

        X_sub = self.X_train[indices]
        y_sub = self.y_train[indices]
        n_samples = len(indices)
        n_classes = len(np.unique(y_sub))

        if n_samples > 0:
            majority = int(np.argmax(np.bincount(y_sub)))
        else:
            majority = 0

        if depth >= self.max_depth or n_samples < self.min_samples_split or n_classes == 1:
            return DecisionTreeNode(value=majority, is_leaf=True, node_id=current_node_id, sample_indices=indices)

        best_gain = -np.inf
        best_feature = None
        best_threshold = None

        n_features = self.X_train.shape[1]
        for feat in range(n_features):
            col_vals = X_sub[:, feat]
            if len(col_vals) == 0:
                continue
            threshold = np.median(col_vals)
            left_mask = col_vals <= threshold
            right_mask = ~left_mask
            if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                continue
            left_y = y_sub[left_mask]
            right_y = y_sub[right_mask]
            gain = self.information_gain(y_sub, left_y, right_y)
            if gain > best_gain:
                best_gain = gain
                best_feature = feat
                best_threshold = threshold

        if best_feature is None or best_gain <= 0:
            return DecisionTreeNode(value=majority, is_leaf=True, node_id=current_node_id, sample_indices=indices)

        node = DecisionTreeNode(
            feature=best_feature,
            threshold=best_threshold,
            value=majority,
            is_leaf=False,
            node_id=current_node_id,
            sample_indices=indices
        )

        feat_vals_global = self.X_train[indices, best_feature]
        left_idx_local = indices[feat_vals_global <= best_threshold]
        right_idx_local = indices[feat_vals_global > best_threshold]

        node.left = self.build_tree(left_idx_local, depth + 1)
        node.right = self.build_tree(right_idx_local, depth + 1)
        return node

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.node_counter = 0
        self.X_train = X.copy()
        self.y_train = y.copy().astype(int)
        all_indices = np.arange(len(y))
        self.root = self.build_tree(all_indices, depth=0)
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

    def get_all_internal_nodes(self, node: DecisionTreeNode = None, nodes_list: list = None):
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

    def _collect_val_indices_map(self, X_val: np.ndarray):
        val_map = {}
        n_val = len(X_val)
        def recurse(node: DecisionTreeNode, val_indices: np.ndarray):
            if node is None:
                return
            val_map[node.node_id] = val_indices
            if node.is_leaf:
                return
            if val_indices.size == 0:
                if node.left is not None:
                    val_map[node.left.node_id] = np.array([], dtype=int)
                if node.right is not None:
                    val_map[node.right.node_id] = np.array([], dtype=int)
                return
            feat = node.feature
            thr = node.threshold
            vals = X_val[val_indices, feat]
            left_mask = vals <= thr
            right_mask = ~left_mask
            left_indices = val_indices[left_mask]
            right_indices = val_indices[right_mask]
            if node.left is not None:
                recurse(node.left, left_indices)
            if node.right is not None:
                recurse(node.right, right_indices)
        all_indices = np.arange(n_val)
        recurse(self.root, all_indices)
        return val_map

    def post_prune(self, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray):
        print("\n" + "="*60)
        print("POST-PRUNING (efficient)")
        print("="*60)
        current_val_preds = self.predict(X_val)
        current_train_preds = self.predict(X_train)
        current_nodes = self.count_nodes()
        current_train_acc = np.mean(current_train_preds == y_train)
        current_val_acc = np.mean(current_val_preds == y_val)
        print(f"Initial nodes: {current_nodes} | Train acc: {current_train_acc:.4f} | Val acc: {current_val_acc:.4f}")
        pruning_history = [{
            'num_nodes': current_nodes,
            'train_acc': current_train_acc,
            'val_acc': current_val_acc
        }]
        iteration = 0
        while True:
            iteration += 1
            val_map = self._collect_val_indices_map(X_val)
            internal_nodes = self.get_all_internal_nodes()
            best_delta = 0
            best_node = None
            for node in internal_nodes:
                val_indices = val_map.get(node.node_id, np.array([], dtype=int))
                if val_indices.size == 0:
                    continue
                current_correct = np.sum(current_val_preds[val_indices] == y_val[val_indices])
                majority = int(node.value) if node.value is not None else 0
                new_correct = np.sum(y_val[val_indices] == majority)
                delta = new_correct - current_correct
                if delta > best_delta:
                    best_delta = delta
                    best_node = node
            if best_node is None or best_delta <= 0:
                print(f"No pruning candidate found in iteration {iteration}. Stopping.")
                break
            val_map = self._collect_val_indices_map(X_val)
            train_indices = best_node.sample_indices if best_node.sample_indices is not None else np.array([], dtype=int)
            val_indices = val_map.get(best_node.node_id, np.array([], dtype=int))
            majority = int(best_node.value) if best_node.value is not None else 0
            best_node.is_leaf = True
            best_node.left = None
            best_node.right = None
            best_node.feature = None
            best_node.threshold = None
            best_node.value = majority
            if train_indices.size > 0:
                current_train_preds[train_indices] = majority
            if val_indices.size > 0:
                current_val_preds[val_indices] = majority
            current_nodes = self.count_nodes()
            current_train_acc = np.mean(current_train_preds == y_train)
            current_val_acc = np.mean(current_val_preds == y_val)
            pruning_history.append({
                'num_nodes': current_nodes,
                'train_acc': current_train_acc,
                'val_acc': current_val_acc
            })
            print(f"Iteration {iteration}: pruned node {best_node.node_id} | Nodes now {current_nodes} | "
                  f"Train acc {current_train_acc:.4f} | Val acc {current_val_acc:.4f}")
            if iteration > 10000:
                print("Iteration limit reached. Stopping.")
                break
        self.pruning_history = pruning_history
        return pruning_history

    def _find_node_by_id(self, node: DecisionTreeNode, node_id: int):
        if node is None:
            return None
        if node.node_id == node_id:
            return node
        left_result = self._find_node_by_id(node.left, node_id)
        if left_result is not None:
            return left_result
        return self._find_node_by_id(node.right, node_id)


def one_hot_encode_data(train_df, val_df, test_df, categorical_threshold=2):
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
    print("="*70)
    print("PART (C): POST-PRUNING")
    print("="*70)
    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)
    test_df = pd.read_csv(test_path)
    print(f"\nLoaded data:")
    print(f"  Train: {train_df.shape}")
    print(f"  Validation: {val_df.shape}")
    print(f"  Test: {test_df.shape}")
    train_encoded, val_encoded, test_encoded, feature_cols = one_hot_encode_data(
        train_df, val_df, test_df
    )
    X_train = train_encoded[feature_cols].values.astype(float)
    y_train = train_encoded['result'].values.astype(int)
    X_val = val_encoded[feature_cols].values.astype(float)
    y_val = val_encoded['result'].values.astype(int)
    X_test = test_encoded[feature_cols].values.astype(float)
    y_test = test_encoded['result'].values.astype(int)
    print(f"\nAfter one-hot encoding: {len(feature_cols)} features")
    return X_train, y_train, X_val, y_val, X_test, y_test


def experiment_with_pruning_single_depth(X_train, y_train, X_val, y_val, X_test, y_test, depth):
    print("\n" + "="*70)
    print(f"EXPERIMENT WITH MAX_DEPTH = {depth}")
    print("="*70)
    dt = DecisionTreeWithPruning(max_depth=depth, min_samples_split=2)
    dt.fit(X_train, y_train)
    initial_nodes = dt.count_nodes()
    initial_train = dt.score(X_train, y_train)
    initial_val = dt.score(X_val, y_val)
    initial_test = dt.score(X_test, y_test)
    print(f"Full tree built: {initial_nodes} nodes")
    print(f"  Train accuracy: {initial_train:.4f}")
    print(f"  Val accuracy:   {initial_val:.4f}")
    print(f"  Test accuracy:  {initial_test:.4f}")
    print(f"\nStarting post-pruning process...")
    pruning_history = dt.post_prune(X_train, y_train, X_val, y_val)
    for record in pruning_history:
        record['test_acc'] = dt.score(X_test, y_test)
    all_results = {depth: pruning_history}
    return dt, all_results


def plot_pruning_results(all_results, depths, out_dir):
    """Plot training, validation, and test accuracies vs number of nodes and save to out_dir"""
    n_depths = len(depths)
    cols = min(2, n_depths)
    rows = (n_depths + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 5*rows))
    if n_depths == 1:
        axes = np.array([axes]).flatten()
    else:
        axes = axes.flatten()
    for idx, depth in enumerate(depths):
        ax = axes[idx]
        history = all_results[depth]
        nodes = [h['num_nodes'] for h in history]
        train_accs = [h['train_acc'] for h in history]
        val_accs = [h['val_acc'] for h in history]
        test_accs = [h['test_acc'] for h in history]
        ax.plot(nodes, train_accs, marker='o', linewidth=2, markersize=6, label='Train Accuracy')
        ax.plot(nodes, val_accs, marker='s', linewidth=2, markersize=6, label='Validation Accuracy')
        ax.plot(nodes, test_accs, marker='^', linewidth=2, markersize=6, label='Test Accuracy')
        ax.set_xlabel('Number of Nodes', fontsize=11)
        ax.set_ylabel('Accuracy', fontsize=11)
        ax.set_title(f'Max Depth = {depth}\nPost-Pruning Effect', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.invert_xaxis()
        best_val_idx = np.argmax(val_accs)
        ax.plot(nodes[best_val_idx], val_accs[best_val_idx], 'g*', markersize=12, label='Best Val')
    plt.tight_layout()
    out_path = os.path.join(out_dir, "pruning_results.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n📊 Pruning results plot saved to: {out_path}")

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    ax1, ax2 = axes
    x_pos = np.arange(len(depths))
    width = 0.25
    initial_test = [all_results[d][0]['test_acc'] for d in depths]
    final_test = [all_results[d][-1]['test_acc'] for d in depths]
    best_val_test = [all_results[d][np.argmax([h['val_acc'] for h in all_results[d]])]['test_acc'] for d in depths]
    ax1.bar(x_pos - width, initial_test, width, label='Initial (Full Tree)')
    ax1.bar(x_pos, final_test, width, label='Final (After Pruning)')
    ax1.bar(x_pos + width, best_val_test, width, label='Best Val Point')
    ax1.set_xlabel('Maximum Depth')
    ax1.set_ylabel('Test Accuracy')
    ax1.set_title('Test Accuracy: Before vs After Pruning')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(depths)
    ax1.legend()
    initial_nodes = [all_results[d][0]['num_nodes'] for d in depths]
    final_nodes = [all_results[d][-1]['num_nodes'] for d in depths]
    reduction_pct = [(initial_nodes[i] - final_nodes[i]) / initial_nodes[i] * 100 for i in range(len(depths))]
    ax2.bar(x_pos - width/2, initial_nodes, width, label='Initial Nodes')
    ax2.bar(x_pos + width/2, final_nodes, width, label='Final Nodes')
    ax2_twin = ax2.twinx()
    ax2_twin.plot(x_pos, reduction_pct, 'go-', linewidth=2, markersize=8, label='Reduction %')
    ax2.set_xlabel('Maximum Depth')
    ax2.set_ylabel('Number of Nodes')
    ax2.set_title('Tree Size Reduction through Pruning')
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(depths)
    ax2.legend(loc='upper left')
    ax2_twin.legend(loc='upper right')
    plt.tight_layout()
    out_path2 = os.path.join(out_dir, "pruning_comparison.png")
    plt.savefig(out_path2, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"📊 Pruning comparison plot saved to: {out_path2}")


def print_analysis(all_results, depths):
    print("\n" + "="*70)
    print("DETAILED ANALYSIS OF POST-PRUNING RESULTS")
    print("="*70)
    for depth in depths:
        history = all_results[depth]
        initial = history[0]
        final = history[-1]
        best_val_idx = np.argmax([h['val_acc'] for h in history])
        best_val = history[best_val_idx]
        print(f"\n{'='*70}")
        print(f"MAX DEPTH = {depth}")
        print(f"{'='*70}")
        print(f"\nInitial Full Tree:")
        print(f"  Nodes: {initial['num_nodes']}")
        print(f"  Train Acc: {initial['train_acc']:.4f}")
        print(f"  Val Acc:   {initial['val_acc']:.4f}")
        print(f"  Test Acc:  {initial['test_acc']:.4f}")
        print(f"\nAfter Pruning (Final):")
        print(f"  Nodes: {final['num_nodes']}")
        print(f"  Train Acc: {final['train_acc']:.4f}")
        print(f"  Val Acc:   {final['val_acc']:.4f}")
        print(f"  Test Acc:  {final['test_acc']:.4f}")
        print(f"\nBest Validation Point:")
        print(f"  Nodes: {best_val['num_nodes']}")
        print(f"  Train Acc: {best_val['train_acc']:.4f}")
        print(f"  Val Acc:   {best_val['val_acc']:.4f}")
        print(f"  Test Acc:  {best_val['test_acc']:.4f}")
        print(f"\nChanges:")
        print(f"  Node Reduction: {initial['num_nodes']} → {final['num_nodes']} "
              f"({(1 - final['num_nodes']/initial['num_nodes'])*100:.1f}% reduction)")
        print(f"  Val Acc Change: {initial['val_acc']:.4f} → {final['val_acc']:.4f} "
              f"({(final['val_acc'] - initial['val_acc'])*100:+.2f}%)")
        print(f"  Test Acc Change: {initial['test_acc']:.4f} → {final['test_acc']:.4f} "
              f"({(final['test_acc'] - initial['test_acc'])*100:+.2f}%)")
    print("\n" + "="*70)
    print("KEY FINDINGS AND OBSERVATIONS")
    print("="*70)
    print("""(Summary text omitted for brevity in submission script)""")


def main():
    if len(sys.argv) != 5:
        print("Usage: python c.py <train_data_path> <val_data_path> <test_data_path> <output_folder_path>")
        sys.exit(1)

    train_path, val_path, test_path, output_folder = sys.argv[1:5]
    os.makedirs(output_folder, exist_ok=True)
    X_train, y_train, X_val, y_val, X_test, y_test = load_data(train_path, val_path, test_path)
    depth = 35
    pruned_tree, all_results = experiment_with_pruning_single_depth(X_train, y_train, X_val, y_val, X_test, y_test, depth)
    preds = pruned_tree.predict(X_test)
    out_csv = os.path.join(output_folder, "result.csv")
    pd.DataFrame({"result": preds}).to_csv(out_csv, index=False)
    print(f"\n✅ Saved test predictions (pruned tree, depth={depth}) to: {out_csv}")
    plot_pruning_results(all_results, [depth], output_folder)
    print_analysis(all_results, [depth])



if __name__ == "__main__":
    main()
