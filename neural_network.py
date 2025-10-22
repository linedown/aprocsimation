import torch
import torch.nn as nn
import torch.optim as optim
import load_excel_data as led
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Создание модели нейросети
class NeuralNetwork(nn.Module):
    def __init__(self, neurons):
        super(NeuralNetwork, self).__init__()
        self.fc1 = torch.nn.Linear(3, neurons)
        self.act1 = torch.nn.Tanh()
        self.fc2 = torch.nn.Linear(neurons, neurons)
        self.act2 = torch.nn.Tanh()
        self.fc3 = torch.nn.Linear(neurons, 1)
    
    def forward(self, x):
        x = self.fc1(x)
        x = self.act1(x)
        x = self.fc2(x)
        x = self.act2(x)
        x = self.fc3(x)
        return x

# Оценка точности
def getAccuracy(model, xTest, yTest):

    yPred = model(xTest)

    n = int(yPred.shape[0])

    acc = 0.0
    for i in range(n):
        acc += (yPred[i].round() == yTest[i].round()).sum()
        print(yPred[i].detach().item(), yTest[i].detach().item())
        
    return acc.detach().item() / n

# Подготовка данных и другие шаги обучения модели
def displayPoints(net, x, y):
    fig = plt.figure()
    ax = fig.add_subplot(121, projection='3d')
    yPred = net.forward(x)
    
    x1 = x[:,0]
    x2 = x[:, 1]
    x3 = x[:, 2]
    y0 = y[:, 0]
    img1 = ax.scatter(x1, x2, x3, c = y0)
    fig.colorbar(img1)
    ax = fig.add_subplot(122, projection='3d')
    y1 = yPred[:, 0]
    print(y1)
    img2 = ax.scatter(x1, x2, x3, c = y1.detach().numpy())
    fig.colorbar(img2)
    plt.show()
    
ds_size = 100000
dataset = led.load_dataset('dataset.xlsx', ds_size)

X_train = torch.from_numpy(dataset[0][:49900]).to(torch.float32)
y_train = torch.from_numpy(dataset[1][:49900]).to(torch.float32)

X_test = torch.from_numpy(dataset[0][99900:]).to(torch.float32)
y_test = torch.from_numpy(dataset[1][99900:]).to(torch.float32)

# Обучение модели
model = NeuralNetwork(150)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

for i in range(5000):
    optimizer.zero_grad()
    yPred = model.forward(X_train)
    loss = criterion(yPred, y_train)
    loss.backward()
    optimizer.step()

# Оценка модели
model.eval()

acc = getAccuracy(model, X_test, y_test)
print(f"Средняя ошибка: No,\tТочность: {acc}")
displayPoints(model, X_test, y_test)
