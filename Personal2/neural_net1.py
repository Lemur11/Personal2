import random
import numpy as np
import matplotlib.pyplot as plt
import idx2numpy

imagefile = 'data/MNIST/raw/train-images-idx3-ubyte'
imagearray = idx2numpy.convert_from_file(imagefile)
label_file = 'data/MNIST/raw/train-labels-idx1-ubyte'
labelarray = idx2numpy.convert_from_file(label_file)


def display_images(data, label=False):
    """Display a few digits from MNIST testing dataset"""
    plt.figure(figsize=(10, 2))
    plt.title("Few images of MNIST dataset")
    # plt.subplot(1, nb_digits_to_display, i + 1)
    plt.imshow(data, cmap='viridis')
    if str(label) != "False":
        plt.title(f"label: {label}")
    else:
        plt.title(f"label: Unknown")
    plt.show()


def label_to_vector(label):
    n = np.zeros([10, 1])
    n[label] = 1
    return n


training_data = [(image.reshape(784, 1) * 0.01, label_to_vector(labelarray[idx])) for idx, image in
                 enumerate(imagearray)]
test_data = random.choices(training_data, k=10000)


# actual code

class Network:
    def __init__(self, sizes):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.biases = [np.random.rand(x, 1) for x in sizes[1:]]
        self.weights = [np.random.randn(y, x) for x, y in zip(sizes[:-1], sizes[1:])]

    def feedforward(self, a):
        for w, b in zip(self.weights, self.biases):
            a = self.sigmoid(np.matmul(w, a) + b)
        return a

    def SGD(self, training_data, epochs, mini_batch_size, eta,
            test_data=None):
        """Train the neural network using mini-batch stochastic
        gradient descent.  The "training_data" is a list of tuples
        "(x, y)" representing the training inputs and the desired
        outputs.  The other non-optional parameters are
        self-explanatory.  If "test_data" is provided then the
        network will be evaluated against the test data after each
        epoch, and partial progress printed out.  This is useful for
        tracking progress, but slows things down substantially."""
        if test_data:
            n_test = len(test_data)
        n = len(training_data)
        for j in range(epochs):
            random.shuffle(training_data)
            mini_batches = [
                training_data[k:k + mini_batch_size]
                for k in range(0, n, mini_batch_size)]
            for mini_batch in mini_batches:
                self.update_mini_batch(mini_batch, eta)
            if test_data:
                print(f"Epoch {j}: {self.evaluate(test_data)} / {n_test}")
            else:
                print(f"Epoch {j} complete")

    def update_mini_batch(self, mini_batch, eta):
        nabla_weights = [np.zeros(w.shape) for w in self.weights]
        nabla_biases = [np.zeros(b.shape) for b in self.biases]
        for x, y in mini_batch:
            d_nabla_biases, d_nabla_weights = self.backprop(x, y)  # gradient for mini batch
            nabla_weights = [nw + dnw for nw, dnw in
                             zip(nabla_weights, d_nabla_weights)]  # sum of gradients of mini batches
            nabla_biases = [nb + dnb for nb, dnb in zip(nabla_biases, d_nabla_biases)]
        # average mini batches gradient and subtract the average from the weights (to decrease the function)
        self.weights = [w - (eta / len(mini_batch)) * nw for w, nw in zip(self.weights, nabla_weights)]
        self.biases = [b - (eta / len(mini_batch)) * nb for b, nb in zip(self.biases, nabla_biases)]

    def backprop(self, data, labels):
        # forward pass
        c_activation = data
        activations = [c_activation]
        z_list = []
        for w, b in zip(self.weights, self.biases):
            z = np.matmul(w, c_activation) + b
            z_list.append(z)
            c_activation = self.sigmoid(z)
            activations.append(c_activation)
        # backward pass
        nabla_weights = [np.zeros(w.shape) for w in self.weights]
        nabla_biases = [np.zeros(b.shape) for b in self.biases]
        current_z_derivative = (c_activation - labels) * self.sigmoid_derivative(z_list[-1])
        nabla_biases[-1] = current_z_derivative
        nabla_weights[-1] = np.matmul(current_z_derivative, activations[-2].T)
        for layer in range(2, self.num_layers):
            z = z_list[-layer]
            sp = self.sigmoid_derivative(z)
            current_z_derivative = np.matmul(self.weights[-layer + 1].T, current_z_derivative) * sp
            nabla_biases[-layer] = current_z_derivative
            nabla_weights[-layer] = np.matmul(current_z_derivative, activations[-layer - 1].T)
        return nabla_biases, nabla_weights

    def evaluate(self, test_data):
        correct = 0
        c_sum = 0
        for x, y in test_data:
            output = self.feedforward(x)
            if np.argmax(output) == np.argmax(y):
                correct += 1
            c_sum += 0.5 * sum((y - output) ** 2)
        print(c_sum / len(test_data))
        return correct

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def sigmoid_derivative(self, x):
        z = self.sigmoid(x)
        return z * (1 - z)


def train():
    net = Network([784, 30, 30, 10])
    net.SGD(training_data, 30, 10, 3)
    print(f"{net.evaluate(test_data)} / {len(test_data)}")
    for idx, w in enumerate(net.weights):
        np.save(f'nn_params/weights_{idx}', w)
    for idx, b in enumerate(net.biases):
        np.save(f'nn_params/biases_{idx}', b)


def use(data):
    net = Network([784, 30, 30, 10])
    biases, weights = [], []
    for x in range(len(net.sizes)-1):
        biases.append(np.load(f'nn_params/biases_{x}.npy'))
        weights.append(np.load(f'nn_params/weights_{x}.npy'))
    net.weights = weights
    net.biases = biases
    output = net.feedforward(data * 0.01)
    print("\n".join([str(x) for x in output.reshape(1, 10).tolist()[0]]))
    display_images(data.reshape(28, 28), np.argmax(output))