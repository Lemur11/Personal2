import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.functional as F

# Possible Columns
# ['PassengerId', 'Survived', 'Pclass', 'Name', 'Sex', 'Age', 'SibSp',
#       'Parch', 'Ticket', 'Fare', 'Cabin', 'Embarked']
COLUMNS = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare']

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')


class PeopleDataset(torch.utils.data.Dataset):
    def __init__(self, csv_file, columns, is_train=True, train_const=0.8, transform=None, target_transform=None):
        self.transform, self.target_transform = transform, target_transform
        df = pd.read_csv(csv_file)[['Survived'] + columns].fillna(0)
        X = df[columns].to_numpy()
        self.size = len(X)
        self.X = np.select([X == 'male', X == 'female'], [0, 1], X).astype(np.float32)
        self.y = df['Survived'].to_numpy()
        if is_train:
            self.X, self.y = self.X[:int(self.size * train_const)], self.y[:int(self.size * train_const)]
        else:
            self.X, self.y = self.X[int(self.size * train_const):], self.y[int(self.size * train_const):]

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        X = self.X[idx]
        y = self.y[idx]
        if self.transform:
            X = self.transform(X)
        if self.target_transform:
            y = self.target_transform(y)
        return X, y


class PredictDataset(torch.utils.data.Dataset):
    def __init__(self, csv_file, columns, transform=None, target_transform=None):
        self.transform, self.target_transform = transform, target_transform
        X = pd.read_csv(csv_file)[columns].fillna(0).to_numpy()
        self.X = np.select([X == 'male', X == 'female'], [0, 1], X).astype(np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        X = self.X[idx]
        if self.transform: X = self.transform(X)
        return X


train_dataset = PeopleDataset('train.csv', COLUMNS, transform=torch.tensor, target_transform=torch.tensor)
test_dataset = PeopleDataset('train.csv', COLUMNS, is_train=False, transform=torch.tensor,
                             target_transform=torch.tensor)
train_data = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
test_data = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=True)

eval_dataset = PredictDataset("test.csv", COLUMNS, transform=torch.tensor)

class Net(nn.Module):
    def __init__(self, sizes, activationFunc, column_len):
        super().__init__()
        sizes = [column_len] + sizes + [2]
        layer_list = nn.ModuleList()
        for idx in range(len(sizes) - 2):
            layer_list.append(nn.Linear(sizes[idx], sizes[idx + 1]))
            layer_list.append(activationFunc)
        layer_list.append(nn.Linear(sizes[-2], sizes[-1]))
        self.layers = nn.Sequential(*layer_list)

    def forward(self, x):
        return self.layers(x)


NET_SIZE = [2000, 2000, 200]
net = Net(NET_SIZE, nn.Sigmoid(), len(COLUMNS)).to(device)


# print(net.forward(train_dataset[0][0].to(device)))

def train(dataloader, optimizer, cost_func, **kwargs):
    optimizer = optimizer(net.parameters(), **kwargs)
    l_s = 0
    for batch_idx, (data, label) in enumerate(dataloader):
        data, label = data.to(device), label.to(device)
        net_out = net.forward(data)
        loss = cost_func(net_out, label)
        l_s += loss.item()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    # print(f"Train Loss: {loss/len(dataloader)}")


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
    nn1 = Net(NET_SIZE, nn.Sigmoid(), len(COLUMNS)).to(device)
    vals = torch.load("model.pth")
    nn1.load_state_dict(vals)
    return nn1.forward(data).argmax().item()


def training():
    test_loss_l = []
    early_stopping = 10000
    for epoch in range(100):
        train(train_data, torch.optim.Adam, nn.CrossEntropyLoss(), lr=0.002)
        correct, loss = test(test_data, nn.CrossEntropyLoss())
        test_loss_l.append(loss)
        test_loss_l = test_loss_l[-early_stopping:]
        print(f"Epoch {epoch + 1}: {correct} / {len(test_data.dataset)}   loss = {loss:>8f}")
        if epoch > early_stopping - 1:
            if loss > test_loss_l[0]:
                break

    torch.save(net.state_dict(), "model.pth")

choice_l = []
for person in eval_dataset:
    person = person.to(device)
    o = use(person)
    choice_l.append(o)

outdf = pd.DataFrame({'PassengerId': list(range(892, len(choice_l)+892)), 'Survived': choice_l})
outdf.to_csv("sol.csv", index=False)

