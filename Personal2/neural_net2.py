import numpy as np
import matplotlib.pyplot as plt
import idx2numpy
from expand_mnist import expand_mnist

imagefile_train = 'data/MNIST/raw/train-images-idx3-ubyte'
label_file_train = 'data/MNIST/raw/train-labels-idx1-ubyte'
imagefile_test = 'data/MNIST/raw/t10k-images-idx3-ubyte'
label_file_test = 'data/MNIST/raw/t10k-labels-idx1-ubyte'
tr_imagearray = idx2numpy.convert_from_file(imagefile_train)
tr_labelarray = idx2numpy.convert_from_file(label_file_train)
t_imagearray = idx2numpy.convert_from_file(imagefile_test)
t_labelarray = idx2numpy.convert_from_file(label_file_test)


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


def one_hot_encode(label):
    l = np.zeros((10, 1))
    l[label] = 1
    return l


# training_data = [(data.reshape((784, 1)) / 255, one_hot_encode(label)) for data, label in
#                  zip(tr_imagearray, tr_labelarray)]
test_data = [(data.reshape((784, 1)) / 255, one_hot_encode(label)) for data, label in
             zip(t_imagearray, t_labelarray)]


class NeuralNet:
    def __init__(self, sizes, activationFunc, costFunc):
        self.sizes = sizes
        self.activationFunc = activationFunc
        self.costFunc = costFunc
        self.smart_weights_biases()

    def SGD(self, training_data, mini_batch_size, eta, lmbda, epochs, test_data=None, early_stopping=False):
        max_count = epochs
        if early_stopping: cost_history = []; no_improvement = False; max_count = early_stopping
        epoch_count = 1
        while epoch_count <= epochs:
            if early_stopping and no_improvement: break
            np.random.shuffle(training_data)
            for inc in range(int(len(training_data) / mini_batch_size)):
                mini_batch = training_data[inc * mini_batch_size: (inc + 1) * mini_batch_size]
                delta_weights = [np.zeros(x.shape) for x in self.weights]
                delta_biases = [np.zeros(x.shape) for x in self.biases]
                for sample in mini_batch:
                    cur_d_weights, cur_d_biases = self.backprop(sample)
                    delta_weights = [x + cur for x, cur in zip(delta_weights, cur_d_weights)]
                    delta_biases = [x + cur for x, cur in zip(delta_biases, cur_d_biases)]
                # includes L2 regularization
                self.weights = [w - (eta / mini_batch_size) * d_w - (eta * lmbda / len(training_data)) * w for w, d_w in
                                zip(self.weights, delta_weights)]
                self.biases = [b - (eta / mini_batch_size) * d_b for b, d_b in zip(self.biases, delta_biases)]
            if test_data:
                eval = self.accuracy(test_data)
                cost = self.total_cost(test_data, lmbda / 6)
                print(
                    f"Epoch {epoch_count}: {eval} / {len(test_data)}, test cost {cost}, training cost {self.total_cost(training_data, lmbda)}")
                if early_stopping and epoch_count > early_stopping:
                    if cost > cost_history[0]:
                        no_improvement = True
                if early_stopping: cost_history.append(cost); cost_history = cost_history[-early_stopping:]
            epoch_count += 1

    def backprop(self, sample):
        data, label = sample
        nabla_b = [np.zeros(b.shape) for b in self.biases]
        nabla_w = [np.zeros(w.shape) for w in self.weights]
        z_s = []
        activations = [data]
        for w, b in zip(self.weights, self.biases):
            z = np.matmul(w, data) + b
            z_s.append(z)
            data = self.activationFunc.func(z)
            activations.append(data)

        delta_z = self.costFunc.derivative(activations[-1], label)  # cross entropy derivative cancels out sigmoid der
        nabla_b[-1] = delta_z
        nabla_w[-1] = delta_z @ activations[-2].T
        for layer in range(2, len(self.sizes)):
            delta_z = (self.weights[-layer + 1].T @ delta_z) * self.activationFunc.derivative(z_s[-layer])
            nabla_b[-layer] = delta_z
            nabla_w[-layer] = delta_z @ activations[-layer - 1].T
        return nabla_w, nabla_b

    def accuracy(self, inp_data):
        eval_count = 0
        for sample in inp_data:
            data, label = sample
            out = self.feedforward(data)
            if np.argmax(out) == np.argmax(label):
                eval_count += 1
        return eval_count

    def total_cost(self, data, lmbda):
        cost = 0.0
        for x, y in data:
            a = self.feedforward(x)
            cost += self.costFunc.func(a, y) / len(data)
        cost += 0.5 * (lmbda / len(data)) * sum(
            np.linalg.norm(w) ** 2 for w in self.weights)
        return cost

    def smart_weights_biases(self):
        self.weights = [np.random.randn(out, inp) / np.sqrt(inp) for inp, out in zip(self.sizes[:-1], self.sizes[1:])]
        self.biases = [np.random.randn(layer_size, 1) for layer_size in self.sizes[1:]]

    def feedforward(self, a):
        for w, b in zip(self.weights, self.biases):
            a = self.activationFunc.func(np.matmul(w, a) + b)
        return a


class Sigmoid:
    @staticmethod
    def func(z):
        return 1 / (1 + np.exp(-z))

    @staticmethod
    def derivative(z):
        return Sigmoid.func(z) * (1 - Sigmoid.func(z))


class CrossEntropy:
    @staticmethod
    def func(a, y):
        return -np.sum(y * np.log(a) + (1 - y) * np.log(1 - a))

    @staticmethod
    def derivative(a, y):
        return a - y


def train():
    big_training = [(image.reshape((784, 1)) / 255, one_hot_encode(label)) for image, label in
                    expand_mnist([(image, label) for image, label in zip(tr_imagearray, tr_labelarray)], 4)]
    net = NeuralNet((784, 100, 100, 10), Sigmoid, CrossEntropy)
    net.SGD(big_training, 30, 2, 5, 10, early_stopping=False, test_data=test_data)
    for idx, w in enumerate(net.weights):
        np.save(f'nn2_params/weights_{idx}', w)
    for idx, b in enumerate(net.biases):
        np.save(f'nn2_params/biases_{idx}', b)


def use(data):
    """Takes image data reshaped to (784, 1) but NOT NORMALIZED
    and returns the activation of the last layer (of which the largest is the network's choice of digit)"""
    net = NeuralNet((784, 100, 100, 10), Sigmoid, CrossEntropy)
    biases, weights = [], []
    for x in range(len(net.sizes) - 1):
        biases.append(np.load(f'nn2_params/biases_{x}.npy'))
        weights.append(np.load(f'nn2_params/weights_{x}.npy'))
    net.weights = weights
    net.biases = biases
    output = net.feedforward(data / 255)
    print("\n".join([str(x) for x in output.reshape(1, 10).tolist()[0]]))
    display_images(data.reshape(28, 28), np.argmax(output))
