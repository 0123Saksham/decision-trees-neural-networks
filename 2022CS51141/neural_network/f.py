import os
import sys
import pickle
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support
from neural_network import NeuralNetwork, load_image_folder_dataset

def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)

def relu_grad(z: np.ndarray) -> np.ndarray:
    return (z > 0).astype(np.float32)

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

def xavier_init(in_dim, out_dim, rng=np.random):
    limit = np.sqrt(6.0 / (in_dim + out_dim))
    return rng.uniform(-limit, limit, size=(in_dim, out_dim)).astype(np.float32)

def load_pretrained_weights(possible_paths):
    """Search possible paths and return the first found path, else None."""
    for p in possible_paths:
        if p and os.path.exists(p):
            return p
    return None

def compute_avg_f1(y_true, y_pred):
    _, _, f1, _ = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    return float(np.mean(f1)), f1

def train_from_scratch(X_train, y_train, X_test, y_test, output_folder, seed=42):
    print("\n=== Training FROM SCRATCH (Digits) ===")
    hidden_layers = [512, 256, 128, 64]
    epochs = 20
    lr = 0.01
    batch_size = 32
    net = ReLUNeuralNetwork(input_dim=X_train.shape[1], hidden_layers=hidden_layers, output_dim=10, seed=seed)
    train_f1_epochs = []
    test_f1_epochs = []

    for ep in range(1, epochs + 1):
        net.train(X_train, y_train, epochs=1, batch_size=batch_size, lr=lr, shuffle=True, verbose=False)
        y_pred_train = net.predict(X_train)
        y_pred_test = net.predict(X_test)
        avg_train_f1, _ = compute_avg_f1(y_train, y_pred_train)
        avg_test_f1, _ = compute_avg_f1(y_test, y_pred_test)
        train_f1_epochs.append(avg_train_f1)
        test_f1_epochs.append(avg_test_f1)
        print(f"[Scratch] Epoch {ep}/{epochs} - Train F1: {avg_train_f1:.4f} - Test F1: {avg_test_f1:.4f}")
    os.makedirs(output_folder, exist_ok=True)
    np.savetxt(
        os.path.join(output_folder, "prediction f_from_scratch.csv"),
        net.predict(X_test) + 1,
        fmt='%d',
        header='prediction',
        comments=''
    )
    np.savetxt(os.path.join(output_folder, "f1_epochs_scratch.csv"), np.vstack([train_f1_epochs, test_f1_epochs]).T,
               header="train_f1,test_f1", delimiter=",", comments='')

    return net, train_f1_epochs, test_f1_epochs

def transfer_and_finetune(X_train, y_train, X_test, y_test, output_folder, consonant_weights_path=None, seed=42):
    print("\n=== TRANSFER LEARNING (Consonant -> Digits) ===")
    hidden_layers = [512, 256, 128, 64]
    epochs = 20
    lr = 0.01
    batch_size = 32
    rng = np.random.RandomState(seed)
    default_search_paths = [
        consonant_weights_path,
        os.path.join(output_folder, "consonant_weights.pkl"),
        "consonant_weights.pkl",
        "consonant_pretrained.pkl",
        os.path.join("outputd", "consonant_weights.pkl"),
        os.path.join("outputs", "consonant_pretrained.pkl"),
    ]
    found_path = load_pretrained_weights(default_search_paths)
    if not found_path:
        print("Warning: No pretrained consonant weights found in default locations.")
        print("Skipping transfer learning. To run transfer learning, place consonant weights file (pickle) at one of:")
        for p in default_search_paths:
            print("  -", p)
        return None, None, None, False
    print("Found pretrained weights at:", found_path)
    with open(found_path, "rb") as fh:
        params_dict = pickle.load(fh)
    keys = [k for k in params_dict.keys()]
    max_layer = 0
    for k in keys:
        if k.startswith("b"):
            try:
                idx = int(k[1:])
                if idx > max_layer:
                    max_layer = idx
            except:
                pass
    original_output_dim = params_dict[f"b{max_layer}"].shape[1]
    in_dim_last = params_dict[f"W{max_layer}"].shape[0]
    net = ReLUNeuralNetwork(input_dim=X_train.shape[1], hidden_layers=hidden_layers, output_dim=original_output_dim, seed=seed)
    net.params = params_dict.copy()
    new_out_dim = 10
    W_new = xavier_init(in_dim_last, new_out_dim, rng=rng)
    b_new = np.zeros((1, new_out_dim), dtype=np.float32)
    net.params[f"W{max_layer}"] = W_new
    net.params[f"b{max_layer}"] = b_new
    net.layers[-1] = new_out_dim
    train_f1_epochs = []
    test_f1_epochs = []
    for ep in range(1, epochs + 1):
        net.train(X_train, y_train, epochs=1, batch_size=batch_size, lr=lr, shuffle=True, verbose=False)
        y_pred_train = net.predict(X_train)
        y_pred_test = net.predict(X_test)
        avg_train_f1, _ = compute_avg_f1(y_train, y_pred_train)
        avg_test_f1, _ = compute_avg_f1(y_test, y_pred_test)
        train_f1_epochs.append(avg_train_f1)
        test_f1_epochs.append(avg_test_f1)
        print(f"[Transfer] Epoch {ep}/{epochs} - Train F1: {avg_train_f1:.4f} - Test F1: {avg_test_f1:.4f}")
    np.savetxt(os.path.join(output_folder, "prediction f_transfer.csv"), net.predict(X_test)+1, fmt='%d', header='prediction', comments='')
    np.savetxt(os.path.join(output_folder, "f1_epochs_transfer.csv"), np.vstack([train_f1_epochs, test_f1_epochs]).T,
               header="train_f1,test_f1", delimiter=",", comments='')
    return net, train_f1_epochs, test_f1_epochs, True

def combine_predictions(output_folder):
    path_scratch = os.path.join(output_folder, "prediction f_from_scratch.csv")
    path_transfer = os.path.join(output_folder, "prediction f_transfer.csv")
    combined_path = os.path.join(output_folder, "prediction_f.csv")

    # Load the predictions (skip header line)
    preds_scratch = np.loadtxt(path_scratch, skiprows=1, dtype=int)
    preds_transfer = np.loadtxt(path_transfer, skiprows=1, dtype=int)

    # Stack them vertically
    combined = np.concatenate([preds_scratch, preds_transfer], axis=0)

    # Save combined predictions with header
    np.savetxt(combined_path, combined, fmt='%d', header='prediction', comments='')

    print(f"✅ Combined predictions saved to: {combined_path}")

def main():
    if len(sys.argv) != 4:
        print("Usage: python f.py <digits_train_data_path> <digits_test_data_path> <output_folder_path>")
        sys.exit(1)

    train_path, test_path, output_folder = sys.argv[1:]
    os.makedirs(output_folder, exist_ok=True)

    print("Loading DIGITS training data from:", train_path)
    X_train, y_train, class_names = load_image_folder_dataset(train_path, image_size=(32, 32))
    print("Loading DIGITS test data from:", test_path)
    X_test, y_test, _ = load_image_folder_dataset(test_path, image_size=(32, 32))
    print(f"Loaded: {X_train.shape[0]} train samples, {X_test.shape[0]} test samples. Feature dim = {X_train.shape[1]}")
    scratch_net, scratch_train_f1, scratch_test_f1 = train_from_scratch(X_train, y_train, X_test, y_test, output_folder)
    consonant_weights_path = None  
    transfer_net, transfer_train_f1, transfer_test_f1, transfer_ran = transfer_and_finetune(
        X_train, y_train, X_test, y_test, output_folder, consonant_weights_path
    )
    combine_predictions(output_folder)
    epochs = len(scratch_train_f1)
    plt.figure(figsize=(8,5))
    plt.plot(range(1, epochs+1), scratch_test_f1, label='Scratch Test F1', marker='o')
    plt.plot(range(1, epochs+1), scratch_train_f1, label='Scratch Train F1', marker='x', alpha=0.6)
    if transfer_ran:
        plt.plot(range(1, epochs+1), transfer_test_f1, label='Transfer Test F1', marker='s')
        plt.plot(range(1, epochs+1), transfer_train_f1, label='Transfer Train F1', marker='d', alpha=0.6)
    plt.xlabel('Epoch')
    plt.ylabel('Average F1 Score')
    plt.title('Digits: Train/Test F1 per epoch (Scratch vs Transfer)')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(output_folder, 'f1_epochs_scratch_vs_transfer.png'))
    plt.close()
    print("\nSaved plots and CSVs to:", os.path.abspath(output_folder))
    if not transfer_ran:
        print("TRANSFER NOT RUN: pretrained consonant weights not found. See earlier message for expected paths.")
    else:
        print("TRANSFER COMPLETED. Predictions and epochs saved.")

if __name__ == "__main__":
    main()
