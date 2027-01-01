import torch

hours = torch.tensor([5., 10., 20., 40., 60., 100.])
price = torch.tensor([300., 600., 1000., 1800., 2500., 3800.])

x = hours / 100
y = price / 1000

w = torch.tensor(0.0, requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
lr = 0.1

for step in range(2000):
    loss = ((w * x + b - y) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
    w.grad.zero_()
    b.grad.zero_()

def fair_price(h):
    with torch.no_grad():
        return (w * (h / 100) + b).item() * 1000

print(fair_price(15), fair_price(30), fair_price(80))