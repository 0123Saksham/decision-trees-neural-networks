import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support
from neural_network import NeuralNetwork, load_image_folder_dataset

def train_and_evaluate(hidden_units, X_train, y_train, X_test, y_test, output_dim, output_folder):
    net = NeuralNetwork(input_dim=X_train.shape[1], hidden_layers=[hidden_units], output_dim=output_dim, seed=42)
    history = net.train(X_train, y_train, epochs=300, batch_size=32, lr=0.01, shuffle=True, verbose=False)
    y_pred_train = net.predict(X_train)
    y_pred_test = net.predict(X_test)
    prec_train, rec_train, f1_train, _ = precision_recall_fscore_support(y_train, y_pred_train, zero_division=0)
    prec_test, rec_test, f1_test, _ = precision_recall_fscore_support(y_test, y_pred_test, zero_division=0)

    print(f"Average Precision (Train): {np.mean(prec_train):.4f}, (Test): {np.mean(prec_test):.4f}")
    print(f"Average Recall    (Train): {np.mean(rec_train):.4f}, (Test): {np.mean(rec_test):.4f}")
    print(f"Average F1 Score  (Train): {np.mean(f1_train):.4f}, (Test): {np.mean(f1_test):.4f}")

    metrics_csv_path = os.path.join(output_folder, f"metrics_hidden_{hidden_units}.csv")
    np.savetxt(
        metrics_csv_path,
        np.vstack([prec_test, rec_test, f1_test]).T,
        fmt="%.4f",
        delimiter=",",
        header="precision,recall,f1_score",
        comments="" 
        )
    pred_csv_path = os.path.join(output_folder, "prediction b.csv")
    np.savetxt(pred_csv_path, y_pred_test + 1, fmt='%d', header='prediction', comments='')

    return np.mean(f1_test)

def main():
    if len(sys.argv) != 4:
        print("Usage: python b.py <train_data_path> <test_data_path> <output_folder_path>")
        sys.exit(1)

    train_path, test_path, output_folder = sys.argv[1:]
    os.makedirs(output_folder, exist_ok=True)

    print("Loading training data...")
    X_train, y_train, class_names = load_image_folder_dataset(train_path, image_size=(32, 32))
    print("Loading test data...")
    X_test, y_test, _ = load_image_folder_dataset(test_path, image_size=(32, 32))

    hidden_units_list = [1, 5, 10, 50, 100]
    avg_f1_scores = []

    for h in hidden_units_list:
        f1_test = train_and_evaluate(h, X_train, y_train, X_test, y_test, len(class_names), output_folder)
        avg_f1_scores.append(f1_test)

    plt.figure()
    plt.plot(hidden_units_list, avg_f1_scores, marker='o')
    plt.title('Average F1 Score vs Hidden Units')
    plt.xlabel('Hidden Layer Units')
    plt.ylabel('Average F1 Score (Test)')
    plt.grid(True)
    plt.savefig(os.path.join(output_folder, 'f1_vs_hidden.png'))
    plt.close()

    print("\nF1 scores across hidden units:")
    for h, f in zip(hidden_units_list, avg_f1_scores):
        print(f"Hidden Units: {h}, Avg Test F1: {f:.4f}")


if __name__ == "__main__":
    main()
