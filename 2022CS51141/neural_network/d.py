import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support
from neural_network import NeuralNetwork, load_image_folder_dataset

def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)

def relu_grad(z_or_a: np.ndarray) -> np.ndarray:
    return (z_or_a > 0).astype(np.float32)

class ReLUNeuralNetwork(NeuralNetwork):
    def __init__(self, input_dim, hidden_layers, output_dim, seed: int = None, weight_scale=None):
        super().__init__(input_dim=input_dim, hidden_layers=hidden_layers, output_dim=output_dim, seed=seed, weight_scale=weight_scale)

    def _forward_once(self, X: np.ndarray):
        a = X.copy().astype(np.float32)
        activations = [a]
        zs = []
        for i in range(1, self.num_layers + 1):
            W = self.params[f'W{i}']
            b = self.params[f'b{i}']
            z = a @ W + b
            zs.append(z)
            if i < self.num_layers:
                a = relu(z)
            else:
                from neural_network import softmax  
                a = softmax(z)
            activations.append(a)
        return zs, activations
    def _backward_once(self, zs, activations, y_true: np.ndarray):
        grads = {}
        m = y_true.shape[0]
        num_classes = self.layers[-1]
        aL = activations[-1]
        from neural_network import one_hot
        Y = one_hot(y_true, num_classes)
        delta = (aL - Y) / m 
        for i in range(self.num_layers, 0, -1):
            a_prev = activations[i - 1]
            dW = a_prev.T @ delta
            db = np.sum(delta, axis=0, keepdims=True)
            grads[f'dW{i}'] = dW
            grads[f'db{i}'] = db
            if i > 1:
                W = self.params[f'W{i}']
                z_prev = zs[i - 2]  
                delta = (delta @ W.T) * relu_grad(z_prev)
        return grads

def train_and_evaluate(hidden_layers, X_train, y_train, X_test, y_test, output_dim, output_folder):
    depth = len(hidden_layers)
    net = ReLUNeuralNetwork(input_dim=X_train.shape[1], hidden_layers=hidden_layers,
                            output_dim=output_dim, seed=42)
    net.train(X_train, y_train, epochs=300, batch_size=32, lr=0.01, shuffle=True, verbose=False)
    weights_path = os.path.join(os.getcwd(), 'consonant_weights.pkl')
    net.save_weights(weights_path)

    print('Saved consonant model weights to:', weights_path)
    y_pred_train = net.predict(X_train)
    y_pred_test = net.predict(X_test)
    prec_train, rec_train, f1_train, _ = precision_recall_fscore_support(y_train, y_pred_train, zero_division=0)
    prec_test, rec_test, f1_test, _ = precision_recall_fscore_support(y_test, y_pred_test, zero_division=0)
    print(f"Average Precision (Train): {np.mean(prec_train):.4f}, (Test): {np.mean(prec_test):.4f}")
    print(f"Average Recall    (Train): {np.mean(rec_train):.4f}, (Test): {np.mean(rec_test):.4f}")
    print(f"Average F1 Score  (Train): {np.mean(f1_train):.4f}, (Test): {np.mean(f1_test):.4f}")
    metrics_csv_path = os.path.join(output_folder, f"metrics_depth_{depth}_relu.csv")
    header = "precision,recall,f1_score"
    np.savetxt(
        metrics_csv_path,
        np.vstack([prec_test, rec_test, f1_test]).T,
        fmt="%.4f",
        delimiter=",",
        header=header,
        comments=""
    )
    pred_csv_path = os.path.join(output_folder, "prediction d.csv")
    np.savetxt(pred_csv_path, y_pred_test + 1, fmt='%d', header='prediction', comments='')

    return np.mean(f1_test)

def main():
    if len(sys.argv) != 4:
        print("Usage: python d.py <train_data_path> <test_data_path> <output_folder_path>")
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

    for layers in hidden_layer_configs:
        f1_test = train_and_evaluate(layers, X_train, y_train, X_test, y_test, len(class_names), output_folder)
        avg_f1_scores.append(f1_test)

    plt.figure()
    plt.plot(range(1, len(hidden_layer_configs) + 1), avg_f1_scores, marker='o')
    plt.title('Average F1 Score vs Network Depth (ReLU)')
    plt.xlabel('Network Depth (# Hidden Layers)')
    plt.ylabel('Average F1 Score (Test)')
    plt.grid(True)
    plt.savefig(os.path.join(output_folder, 'f1_vs_depth_relu.png'))
    plt.close()

    print("\nAverage F1 scores across depths (ReLU):")
    for layers, f in zip(hidden_layer_configs, avg_f1_scores):
        print(f"Depth {len(layers)} ({layers}): Avg Test F1 = {f:.4f}")


if __name__ == "__main__":
    main()
