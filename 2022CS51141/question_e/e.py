import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

RANDOM_STATE = 42
def load_and_one_hot(train_path, val_path, test_path, target_col="result"):
    train_df = pd.read_csv(train_path)
    val_df   = pd.read_csv(val_path)
    test_df  = pd.read_csv(test_path)

    for df, name in [(train_df, 'train'), (val_df, 'val'), (test_df, 'test')]:
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not in {name} dataframe")

    y_train = train_df[target_col].astype(int).values
    y_val   = val_df[target_col].astype(int).values
    y_test  = test_df[target_col].astype(int).values

    X_train_df = train_df.drop(columns=[target_col]).copy()
    X_val_df   = val_df.drop(columns=[target_col]).copy()
    X_test_df  = test_df.drop(columns=[target_col]).copy()
    concat = pd.concat([X_train_df, X_val_df, X_test_df], axis=0, ignore_index=True)
    concat_dummies = pd.get_dummies(concat, drop_first=False)

    n_train, n_val, n_test = len(X_train_df), len(X_val_df), len(X_test_df)
    train_d = concat_dummies.iloc[0:n_train].reset_index(drop=True)
    val_d   = concat_dummies.iloc[n_train:n_train+n_val].reset_index(drop=True)
    test_d  = concat_dummies.iloc[n_train+n_val:n_train+n_val+n_test].reset_index(drop=True)

    return (
        train_d.values.astype(float),
        y_train,
        val_d.values.astype(float),
        y_val,
        test_d.values.astype(float),
        y_test,
        train_d.columns.tolist()
    )

def experiment_vary_depth(X_train, y_train, X_val, y_val, X_test, y_test, depths):
    results = {}
    for d in depths:
        clf = DecisionTreeClassifier(criterion='entropy', max_depth=d, random_state=RANDOM_STATE)
        clf.fit(X_train, y_train)

        train_acc = accuracy_score(y_train, clf.predict(X_train))
        val_acc   = accuracy_score(y_val, clf.predict(X_val))
        test_acc  = accuracy_score(y_test, clf.predict(X_test))

        results[d] = {'model': clf, 'train_acc': train_acc, 'val_acc': val_acc, 'test_acc': test_acc}
        print(f"max_depth={d:2d}  | train={train_acc:.4f}  val={val_acc:.4f}  test={test_acc:.4f}")

    best_depth = max(sorted(depths), key=lambda dd: (results[dd]['val_acc'], -dd))
    print(f"\nBest max_depth by validation acc: {best_depth} (val_acc={results[best_depth]['val_acc']:.4f})")
    return results, best_depth

def experiment_vary_ccp_alpha(X_train, y_train, X_val, y_val, X_test, y_test, alphas):
    results = {}
    for alpha in alphas:
        clf = DecisionTreeClassifier(criterion='entropy', ccp_alpha=alpha, random_state=RANDOM_STATE)
        clf.fit(X_train, y_train)

        train_acc = accuracy_score(y_train, clf.predict(X_train))
        val_acc   = accuracy_score(y_val, clf.predict(X_val))
        test_acc  = accuracy_score(y_test, clf.predict(X_test))

        results[alpha] = {'model': clf, 'train_acc': train_acc, 'val_acc': val_acc, 'test_acc': test_acc}
        print(f"ccp_alpha={alpha:.6f}  | train={train_acc:.4f}  val={val_acc:.4f}  test={test_acc:.4f}")

    best_alpha = max(sorted(alphas), key=lambda a: (results[a]['val_acc'], -a))
    print(f"\nBest ccp_alpha by validation acc: {best_alpha} (val_acc={results[best_alpha]['val_acc']:.4f})")
    return results, best_alpha
def main(train_path, val_path, test_path, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    print("Loading and preprocessing data...")
    X_train, y_train, X_val, y_val, X_test, y_test, feat_names = load_and_one_hot(train_path, val_path, test_path)
    print(f"Shapes: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")

    depths = [15, 25, 35, 45]
    print("\n=== (i) Varying max_depth ===")
    depth_results, best_depth = experiment_vary_depth(X_train, y_train, X_val, y_val, X_test, y_test, depths)

    alphas = [0.0, 0.0001, 0.0003, 0.0005]
    print("\n=== (ii) Varying ccp_alpha ===")
    ccp_results, best_alpha = experiment_vary_ccp_alpha(X_train, y_train, X_val, y_val, X_test, y_test, alphas)

    best_depth_acc = depth_results[best_depth]['val_acc']
    best_alpha_acc = ccp_results[best_alpha]['val_acc']

    if best_alpha_acc >= best_depth_acc:
        final_model = ccp_results[best_alpha]['model']
        print(f"\n✅ Selected final model: ccp_alpha={best_alpha} (val_acc={best_alpha_acc:.4f})")
    else:
        final_model = depth_results[best_depth]['model']
        print(f"\n✅ Selected final model: max_depth={best_depth} (val_acc={best_depth_acc:.4f})")

    preds = final_model.predict(X_test)
    out_csv = os.path.join(output_folder, "result.csv")
    pd.DataFrame({"result": preds}).to_csv(out_csv, index=False)
    print(f"\n✅ Saved test predictions for best model to: {out_csv}")

    depth_summary = pd.DataFrame([
        {'max_depth': d, **{k: v for k, v in depth_results[d].items() if k != 'model'}} for d in depths
    ])
    depth_summary.to_csv(os.path.join(output_folder, "depth_experiment_summary.csv"), index=False)

    ccp_summary = pd.DataFrame([
        {'ccp_alpha': a, **{k: v for k, v in ccp_results[a].items() if k != 'model'}} for a in alphas
    ])
    ccp_summary.to_csv(os.path.join(output_folder, "ccp_alpha_experiment_summary.csv"), index=False)

    print(f"✅ Saved experiment summaries in: {output_folder}")

if __name__ == "__main__":
    if len(sys.argv) != 5:
        print("Usage: python part_e_sklearn_decision_tree.py <train_data_path> <val_data_path> <test_data_path> <output_folder_path>")
        sys.exit(1)
    train_path, val_path, test_path, output_folder = sys.argv[1:]
    main(train_path, val_path, test_path, output_folder)
