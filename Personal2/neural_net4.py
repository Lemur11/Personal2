import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

BATCH_SIZE = 32

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')

train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transforms.ToTensor())
test_dataset = torchvision.datasets.MNIST(root='./data', train=False, transform=transforms.ToTensor())
train_data = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_data = torch.utils.data.DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=True)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 6, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(6, 16, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),
            nn.Linear(120, 84),
            nn.ReLU(),
            nn.Linear(84, 10),
            nn.ReLU()
        )

    def forward(self, x):
        return self.layers(x)


net = Net().to(device)


def train(dataloader, optimizer, cost_func, **kwargs):
    optimizer = optimizer(net.parameters(), **kwargs)
    for batch_idx, (data, label) in enumerate(dataloader):
        data, label = data.to(device), label.to(device)
        net_out = net.forward(data)
        loss = cost_func(net_out, label)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        # if batch_idx % 100 == 0:
        #     print(f"{(batch_idx+1)*len(data)}/{len(dataloader.dataset)}: {loss.item()}")


def test(dataloader, cost_func):
    correct = 0
    loss_sum = 0
    for data, label in dataloader:
        data, label = data.to(device), label.to(device)
        net_out = net.forward(data)
        correct += (net_out.argmax(1) == label).type(torch.float).sum().item()
        loss_sum += cost_func(net_out, label).item()
    return int(correct), loss_sum / len(dataloader)


def use(data):
    data = torch.tensor(data).to(device)
    nn1 = Net().to(device)
    nn1.load_state_dict(torch.load("model.pth"))
    return nn1.forward(data).argmax(1).item()


if __name__ == '__main__':
    test_loss_l = []
    early_stopping = 8
    for epoch in range(30):
        train(train_data, torch.optim.SGD, nn.CrossEntropyLoss(), lr=0.01)
        correct, loss = test(test_data, nn.CrossEntropyLoss())
        test_loss_l.append(loss)
        test_loss_l = test_loss_l[-early_stopping:]
        print(f"Epoch {epoch + 1}: {correct} / {len(test_data.dataset)}   loss = {loss:>8f}")
        if epoch > early_stopping - 1:
            if loss > test_loss_l[0]:
                break

    torch.save(net.state_dict(), "model.pth")
