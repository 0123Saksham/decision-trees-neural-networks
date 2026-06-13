import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support
from sklearn.neural_network import MLPClassifier
from neural_network import load_image_folder_dataset


def train_and_eval_sklearn(hidden_layers, X_train, y_train, X_test, y_test, output_folder):
    depth = len(hidden_layers)
    clf = MLPClassifier(
        hidden_layer_sizes=tuple(hidden_layers),
        activation='relu',
        solver='sgd',
        alpha=0.0,
        batch_size=32,
        learning_rate='constant',
        learning_rate_init=0.01,
        max_iter=300,              
        early_stopping=True,       
        validation_fraction=0.1,
        n_iter_no_change=5,
        tol=1e-4,
        random_state=42,
        verbose=False,)

    clf.fit(X_train, y_train)
    y_pred_train = clf.predict(X_train)
    y_pred_test = clf.predict(X_test)
    prec_train, rec_train, f1_train, _ = precision_recall_fscore_support(y_train, y_pred_train, zero_division=0)
    prec_test, rec_test, f1_test, _ = precision_recall_fscore_support(y_test, y_pred_test, zero_division=0)
    print(f"Average Precision (Train): {np.mean(prec_train):.4f}, (Test): {np.mean(prec_test):.4f}")
    print(f"Average Recall    (Train): {np.mean(rec_train):.4f}, (Test): {np.mean(rec_test):.4f}")
    print(f"Average F1 Score  (Train): {np.mean(f1_train):.4f}, (Test): {np.mean(f1_test):.4f}")
    print(f"Stopped after {clf.n_iter_} iterations (n_iter_).")
    metrics_csv_path = os.path.join(output_folder, f"metrics_depth_{depth}_sklearn.csv")
    header = "class,precision,recall,f1_score"
    with open(metrics_csv_path, "w") as fh:
        fh.write(header + "\n")
        for cls_idx in range(len(prec_test)):
            fh.write(f"{cls_idx},{prec_test[cls_idx]:.4f},{rec_test[cls_idx]:.4f},{f1_test[cls_idx]:.4f}\n")
    pred_csv_path = os.path.join(output_folder, "prediction e.csv")
    np.savetxt(pred_csv_path, y_pred_test + 1, fmt='%d', header='prediction', comments='')
    return np.mean(f1_test), (prec_train, rec_train, f1_train, prec_test, rec_test, f1_test)


def main():
    if len(sys.argv) != 4:
        print("Usage: python e.py <train_data_path> <test_data_path> <output_folder_path>")
        sys.exit(1)
    train_path, test_path, output_folder = sys.argv[1:]
    os.makedirs(output_folder, exist_ok=True)
    print("Loading training data...")
    X_train, y_train, class_names = load_image_folder_dataset(train_path, image_size=(32, 32))
    print("Loading test data...")
    X_test, y_test, _ = load_image_folder_dataset(test_path, image_size=(32, 32))
    hidden_layer_configs = [
        [512],
        [512, 256],
        [512, 256, 128],
        [512, 256, 128, 64]
    ]
    avg_f1_scores = []
    per_config_metrics = {}
    for layers in hidden_layer_configs:
        avg_f1, metrics = train_and_eval_sklearn(layers, X_train, y_train, X_test, y_test, output_folder)
        avg_f1_scores.append(avg_f1)
        per_config_metrics[tuple(layers)] = metrics
    plt.figure()
    depths = list(range(1, len(hidden_layer_configs) + 1))
    plt.plot(depths, avg_f1_scores, marker='o')
    plt.title('Average F1 Score vs Network Depth (MLPClassifier - SGD)')
    plt.xlabel('Network Depth (# Hidden Layers)')
    plt.ylabel('Average F1 Score (Test)')
    plt.grid(True)
    plt.savefig(os.path.join(output_folder, 'f1_vs_depth_sklearn.png'))
    plt.close()
    print("\nAverage F1 scores across depths (sklearn MLPClassifier):")
    for layers, f in zip(hidden_layer_configs, avg_f1_scores):
        print(f"Depth {len(layers)} ({layers}): Avg Test F1 = {f:.4f}")
    summary_csv = os.path.join(output_folder, "summary_f1_sklearn.csv")
    with open(summary_csv, "w") as fh:
        fh.write("depth,hidden_layers,avg_test_f1\n")
        for layers, f in zip(hidden_layer_configs, avg_f1_scores):
            fh.write(f"{len(layers)},{'|'.join(map(str, layers))},{f:.4f}\n")

    print(f"\nAll outputs written to: {os.path.abspath(output_folder)}")
    print("Note: prediction e.csv contains predictions from the last evaluated configuration (deepest network).")


if __name__ == "__main__":
    main()
