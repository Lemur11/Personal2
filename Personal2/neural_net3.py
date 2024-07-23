import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transforms.ToTensor())
test_dataset = torchvision.datasets.MNIST(root='./data', train=False, transform=transforms.ToTensor())
train_data = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
test_data = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=True)


class nn1(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        module_list = torch.nn.ModuleList([nn.Flatten()])
        sizes = [784] + hidden_size + [10]
        for idx, size in enumerate(sizes[:-1]):
            module_list.append(nn.Linear(size, sizes[idx + 1]))
            module_list.append(nn.Sigmoid())
        self.linear_relu_stack = nn.Sequential(*module_list)

    def forward(self, x):
        return self.linear_relu_stack(x)


net = nn1([100]).to(device)
print(net)


def train(data, model, loss_fn, optimizer, lr, momentum, l2, nesterov):
    optimizer = optimizer(model.parameters(), lr=lr, momentum=momentum, weight_decay=l2, nesterov=nesterov)
    for batch_idx, (image, label) in enumerate(data):
        image, label = image.to(device), label.to(device)
        net_out = model.forward(image)
        loss = loss_fn(net_out, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # if batch_idx % 100 == 0:
        #     loss, current = loss.item(), (batch_idx + 1) * len(image)
        #     print(f"Loss: {loss:>7f}  [{current:>5d}/{len(data.dataset):>5d}]")


def test(dataloader, model, loss_fn):
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for image, label in dataloader:
            image, label = image.to(device), label.to(device)
            pred = model(image)
            test_loss += loss_fn(pred, label).item()
            correct += (pred.argmax(1) == label).type(torch.float).sum().item()
    test_loss /= num_batches
    return correct, test_loss


test_loss_l = []
early_stopping = 5
for epoch in range(30):
    train(train_data, net, nn.CrossEntropyLoss(), torch.optim.SGD, lr=2, momentum=0.9, l2=0.000001, nesterov=True)
    correct, test_loss = test(test_data, net, nn.CrossEntropyLoss())
    test_loss_l.append(test_loss)
    test_loss_l = test_loss_l[-early_stopping:]
    print(f"Epoch {epoch + 1}: Accuracy: {int(correct)} / {len(test_data.dataset)}, Avg loss: {test_loss:>8f}")
    if epoch > early_stopping - 1:
        if test_loss > test_loss_l[0]:
            break
