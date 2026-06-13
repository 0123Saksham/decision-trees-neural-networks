import os
import cv2
import numpy as np
import pickle
from typing import List, Tuple, Optional, Dict


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_grad(a: np.ndarray) -> np.ndarray:
    return a * (1.0 - a)

def softmax(z: np.ndarray) -> np.ndarray:
    z_max = np.max(z, axis=1, keepdims=True)
    e = np.exp(z - z_max)
    s = e / np.sum(e, axis=1, keepdims=True)
    return s

def one_hot(y: np.ndarray, num_classes: int) -> np.ndarray:
    y = y.astype(int)
    oh = np.zeros((y.shape[0], num_classes), dtype=np.float32)
    oh[np.arange(y.shape[0]), y] = 1.0
    return oh


class NeuralNetwork:
    def __init__(
        self,
        input_dim: int,
        hidden_layers: List[int],
        output_dim: int,
        seed: Optional[int] = None,
        weight_scale: Optional[float] = None,
    ) -> None:
        if seed is not None:
            np.random.seed(seed)
        self.layers = [input_dim] + hidden_layers + [output_dim]
        self.num_layers = len(self.layers) - 1  
        self.params: Dict[str, np.ndarray] = {}
        self._init_params(weight_scale)

    def _init_params(self, weight_scale: Optional[float]) -> None:
        for i in range(self.num_layers):
            in_dim = self.layers[i]
            out_dim = self.layers[i + 1]
            limit = np.sqrt(6.0 / (in_dim + out_dim))
            W = np.random.uniform(-limit, limit, size=(in_dim, out_dim))
            b = np.zeros((1, out_dim), dtype=np.float32)
            if weight_scale is not None:
                W = W * weight_scale
            self.params[f'W{i+1}'] = W.astype(np.float32)
            self.params[f'b{i+1}'] = b.astype(np.float32)

    def _forward_once(self, X: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
        a = X.copy().astype(np.float32)
        activations = [a]
        zs: List[np.ndarray] = []
        for i in range(1, self.num_layers + 1):
            W = self.params[f'W{i}']
            b = self.params[f'b{i}']
            z = a @ W + b  
            zs.append(z)
            if i < self.num_layers:
                a = sigmoid(z)
            else:
                a = softmax(z)
            activations.append(a)
        return zs, activations

    def compute_loss(self, y_true: np.ndarray, y_pred_prob: np.ndarray) -> float:
        m = y_true.shape[0]
        eps = 1e-12
        clipped = np.clip(y_pred_prob, eps, 1.0 - eps)
        log_lik = -np.log(clipped[np.arange(m), y_true.astype(int)])
        return float(np.mean(log_lik))

    def _backward_once(self, zs: List[np.ndarray], activations: List[np.ndarray], y_true: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute gradients for a single batch using backpropagation.

        Returns gradients dict with keys dW1..dWn and db1..dbn
        """
        grads: Dict[str, np.ndarray] = {}
        m = y_true.shape[0]
        num_classes = self.layers[-1]
        # output activation (probabilities)
        aL = activations[-1]  # shape (m, num_classes)
        # convert y to one-hot
        Y = one_hot(y_true, num_classes)
        # derivative of loss w.r.t net(L) as provided:
        # for true class: ok - 1, else ok
        # This is simply (aL - Y)
        delta = (aL - Y) / m  # averaged over batch

        for i in range(self.num_layers, 0, -1):
            a_prev = activations[i - 1]  #
            dW = a_prev.T @ delta  # shape (in_dim, out_dim)
            db = np.sum(delta, axis=0, keepdims=True)
            grads[f'dW{i}'] = dW
            grads[f'db{i}'] = db
            if i > 1:
                W = self.params[f'W{i}']
                delta = (delta @ W.T) * sigmoid_grad(activations[i - 1])
        return grads

    def update_params(self, grads: Dict[str, np.ndarray], lr: float) -> None:
        for i in range(1, self.num_layers + 1):
            self.params[f'W{i}'] -= lr * grads[f'dW{i}']
            self.params[f'b{i}'] -= lr * grads[f'db{i}']

    def predict_proba(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        n = X.shape[0]
        probs = []
        for i in range(0, n, batch_size):
            xb = X[i:i+batch_size]
            zs, acts = self._forward_once(xb)
            probs.append(acts[-1])
        return np.vstack(probs)

    def predict(self, X: np.ndarray, batch_size: int = 256) -> np.ndarray:
        probs = self.predict_proba(X, batch_size)
        return np.argmax(probs, axis=1)

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 10,
        batch_size: int = 64,
        lr: float = 0.01,
        shuffle: bool = True,
        verbose: bool = True,
    ) -> Dict[str, List[float]]:
        history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
        }
        n = X_train.shape[0]
        indices = np.arange(n)
        for ep in range(1, epochs + 1):
            if shuffle:
                np.random.shuffle(indices)
                X_train = X_train[indices]
                y_train = y_train[indices]

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                xb = X_train[start:end]
                yb = y_train[start:end]
                zs, acts = self._forward_once(xb)
                grads = self._backward_once(zs, acts, yb)
                self.update_params(grads, lr)

            train_probs = self.predict_proba(X_train, batch_size=512)
            train_loss = self.compute_loss(y_train, train_probs)
            train_preds = np.argmax(train_probs, axis=1)
            train_acc = np.mean(train_preds == y_train)
            history['train_loss'].append(train_loss)
            history['train_acc'].append(float(train_acc))

            if X_val is not None and y_val is not None:
                val_probs = self.predict_proba(X_val, batch_size=512)
                val_loss = self.compute_loss(y_val, val_probs)
                val_preds = np.argmax(val_probs, axis=1)
                val_acc = np.mean(val_preds == y_val)
                history['val_loss'].append(val_loss)
                history['val_acc'].append(float(val_acc))
            else:
                history['val_loss'].append(None)
                history['val_acc'].append(None)

            if verbose:
                msg = f'Epoch {ep}/{epochs} - train_loss: {train_loss:.4f} - train_acc: {train_acc:.4f}'
                if X_val is not None and y_val is not None:
                    msg += f' - val_loss: {val_loss:.4f} - val_acc: {val_acc:.4f}'
                print(msg)

        return history

    def save_weights(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.params, f)

    def load_weights(self, path: str) -> None:
        with open(path, 'rb') as f:
            self.params = pickle.load(f)


def load_image_folder_dataset(folder_path: str, image_size: Tuple[int, int] = (32, 32)) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    class_dirs = [d for d in sorted(os.listdir(folder_path)) if os.path.isdir(os.path.join(folder_path, d))]
    X_list = []
    y_list = []
    class_names = []

    for idx, cname in enumerate(class_dirs):
        class_names.append(cname)
        class_folder = os.path.join(folder_path, cname)
        for fname in sorted(os.listdir(class_folder)):
            if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
                fpath = os.path.join(class_folder, fname)
                try:
                    img = cv2.imread(fpath, cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        raise ValueError("Image could not be read")

                    img_resized = cv2.resize(img, image_size)
                    arr = img_resized.astype(np.float32) / 255.0

                    X_list.append(arr.flatten())
                    y_list.append(idx)
                except Exception as e:
                    print(f'Warning: skipping {fpath}: {e}')

    X = np.vstack(X_list).astype(np.float32)
    y = np.array(y_list, dtype=np.int32)
    return X, y, class_names

