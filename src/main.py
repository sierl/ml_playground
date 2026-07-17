"""
A simple neural network built from scratch with numpy.
"""

import numpy as np


# copied from https://github.com/keras-team/keras/blob/master/keras/src/datasets/mnist.py
def load_data(path="mnist.npz"):
    """Loads the MNIST dataset.

    This is a dataset of 60,000 28x28 grayscale images of the 10 digits,
    along with a test set of 10,000 images.
    More info can be found at the
    [MNIST homepage](http://yann.lecun.com/exdb/mnist/).

    Args:
        path: path where to cache the dataset locally
            (relative to `~/.keras/datasets`).

    Returns:
        Tuple of NumPy arrays: `(x_train, y_train), (x_test, y_test)`.

    **`x_train`**: `uint8` NumPy array of grayscale image data with shapes
      `(60000, 28, 28)`, containing the training data. Pixel values range
      from 0 to 255.

    **`y_train`**: `uint8` NumPy array of digit labels (integers in range 0-9)
      with shape `(60000,)` for the training data.

    **`x_test`**: `uint8` NumPy array of grayscale image data with shapes
      `(10000, 28, 28)`, containing the test data. Pixel values range
      from 0 to 255.

    **`y_test`**: `uint8` NumPy array of digit labels (integers in range 0-9)
      with shape `(10000,)` for the test data.

    Example:

    ```python
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    assert x_train.shape == (60000, 28, 28)
    assert x_test.shape == (10000, 28, 28)
    assert y_train.shape == (60000,)
    assert y_test.shape == (10000,)
    ```

    License:

    Yann LeCun and Corinna Cortes hold the copyright of MNIST dataset,
    which is a derivative work from original NIST datasets.
    MNIST dataset is made available under the terms of the
    [Creative Commons Attribution-Share Alike 3.0 license.](
        https://creativecommons.org/licenses/by-sa/3.0/)
    """
    origin_folder = (
        "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"
    )
    with np.load(path, allow_pickle=False) as f:
        x_train, y_train = f["x_train"], f["y_train"]
        x_test, y_test = f["x_test"], f["y_test"]

        # return (x_train, y_train), (x_test, y_test)
        return (x_train.reshape(60000, 784), y_train), (x_test.reshape(10000, 784), y_test)


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    return (z > 0).astype(z.dtype)


# https://stackoverflow.com/questions/47372685/softmax-function-in-neural-network-python
def softmax(z):
    # subtract max for numerical stability
    z_shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z_shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def cross_entropy_loss(probs, y_true):
    """
    probs:   (N, C) predicted probabilities from softmax
    y_true:  (N,)   integer class labels
    """
    n = probs.shape[0]
    # small epsilon to avoid log(0)
    eps = 1e-12
    correct_logprobs = -np.log(probs[np.arange(n), y_true] + eps)
    return np.sum(correct_logprobs) / n


class NeuralNetwork:
    def __init__(self, layer_sizes, seed=42):
        """
        layer_sizes: list of ints, e.g. [input_dim, hidden1, hidden2, ..., num_classes]
        """
        self.layer_sizes = layer_sizes
        self.num_layers = len(layer_sizes) - 1
        rng = np.random.default_rng(seed)

        self.weights = []
        self.biases = []
        for i in range(self.num_layers):
            fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
            # He initialization (good pairing with ReLU)
            w = rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)
            b = np.zeros((1, fan_out))
            self.weights.append(w)
            self.biases.append(b)

    def forward(self, X):
        """
        Runs a forward pass and caches intermediate values needed for backprop.
        Returns final softmax probabilities.
        """
        self.z_cache = []   # pre-activations
        self.a_cache = [X]  # activations (a_cache[0] = input)

        a = X
        for i in range(self.num_layers):
            z = a @ self.weights[i] + self.biases[i]
            self.z_cache.append(z)

            if i < self.num_layers - 1:
                a = relu(z)          # hidden layers use ReLU
            else:
                a = softmax(z)        # output layer uses softmax

            self.a_cache.append(a)

        return a  # predicted probabilities

    def backward(self, y_true, learning_rate=0.01):
        """
        Computes gradients via backpropagation and updates weights in-place.
        y_true: (N,) integer class labels
        """
        n = y_true.shape[0]
        grads_w = [None] * self.num_layers
        grads_b = [None] * self.num_layers

        # Output layer gradient
        # For softmax + cross-entropy, dL/dz = probs - one_hot(y_true)
        probs = self.a_cache[-1]
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(n), y_true] = 1
        dz = (probs - one_hot) / n  # (N, num_classes)

        # Backpropagate through layers
        for i in reversed(range(self.num_layers)):
            a_prev = self.a_cache[i]  # activation feeding INTO this layer

            grads_w[i] = a_prev.T @ dz
            grads_b[i] = np.sum(dz, axis=0, keepdims=True)

            if i > 0:  # propagate error to the previous layer
                da_prev = dz @ self.weights[i].T
                dz = da_prev * relu_derivative(self.z_cache[i - 1])

        # Gradient descent update
        for i in range(self.num_layers):
            self.weights[i] -= learning_rate * grads_w[i]
            self.biases[i] -= learning_rate * grads_b[i]

    def train(self, X, y, epochs=1000, learning_rate=0.01, batch_size=None, verbose=True):
        n = X.shape[0]
        batch_size = batch_size or n  # default: full-batch gradient descent
        history = []

        for epoch in range(epochs):
            # shuffle data each epoch
            perm = np.random.permutation(n)
            X_shuffled, y_shuffled = X[perm], y[perm]

            for start in range(0, n, batch_size):
                end = start + batch_size
                X_batch = X_shuffled[start:end]
                y_batch = y_shuffled[start:end]

                probs = self.forward(X_batch)
                self.backward(y_batch, learning_rate)

            # log loss/accuracy on full dataset once per epoch
            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
                full_probs = self.forward(X)
                loss = cross_entropy_loss(full_probs, y)
                acc = self.accuracy(X, y)
                history.append((epoch, loss, acc))
                print(
                    f"Epoch {epoch:4d} | loss: {loss:.4f} | accuracy: {acc:.4f}")

        return history

    def predict(self, X):
        probs = self.forward(X)
        return np.argmax(probs, axis=1)

    def accuracy(self, X, y):
        preds = self.predict(X)
        return np.mean(preds == y)


if __name__ == "__main__":
    (X_train, y_train), (X_test, y_test) = load_data()

    # Pixels come in as uint8, range [0, 255]. Cast to float and scale to
    # [0, 1] -- this matters a lot: unscaled inputs combined with He-init
    # weights sized for ~unit-variance inputs will cause very large,
    # unstable activations/gradients.
    X_train = X_train.astype(np.float64) / 255.0
    X_test = X_test.astype(np.float64) / 255.0

    # Labels are uint8 digits 0-9, already exactly what cross_entropy_loss
    # and the one-hot construction in backward() expect (integer class ids
    # used for fancy indexing), so no further work needed there.
    y_train = y_train.astype(np.int64)
    y_test = y_test.astype(np.int64)

    print(f"train: {X_train.shape}, {y_train.shape}")
    print(f"test:  {X_test.shape}, {y_test.shape}")

    nn = NeuralNetwork(layer_sizes=[28*28, 128, 16, 10], seed=77)

    train_acc = nn.accuracy(X_train, y_train)
    test_acc = nn.accuracy(X_test, y_test)
    print(f"\nInitial train accuracy: {train_acc:.4f}")
    print(f"Initial test accuracy:  {test_acc:.4f}")

    # 3. Train
    nn.train(X_train, y_train, epochs=100, learning_rate=0.1,
             batch_size=128, verbose=True)

    # 4. Final evaluation
    train_acc = nn.accuracy(X_train, y_train)
    test_acc = nn.accuracy(X_test, y_test)
    print(f"\nFinal train accuracy: {train_acc:.4f}")
    print(f"Final test accuracy:  {test_acc:.4f}")
