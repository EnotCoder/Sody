import torch

data = [
    ("как установить библиотеку через pip", 1),
    ("написал функцию и список на python", 1),
    ("ошибка в цикле for и словаре", 1),
    ("запустил скрипт в venv", 1),
    ("сварил борщ и испёк хлеб", 0),
    ("вчера сыграли в футбол", 0),
    ("купил билеты на море", 0),
    ("посмотрел новый фильм в кино", 0),
]

words = sorted({w for text, _ in data for w in text.lower().split()})
word_to_id = {w: i for i, w in enumerate(words)}

def to_vector(text):
    v = torch.zeros(len(words))
    for w in text.lower().split():
        if w in word_to_id:
            v[word_to_id[w]] = 1.0
    return v

X = torch.stack([to_vector(t) for t, _ in data])
y = torch.tensor([float(label) for _, label in data])

#print(X.shape, y)

import torch.nn.functional as F

w = torch.zeros(len(words), requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)
lr = 0.5

for step in range(300):
    logits = X @ w + b
    loss = F.binary_cross_entropy_with_logits(logits, y)
    loss.backward()
    with torch.no_grad():
        w -= lr * w.grad
        b -= lr * b.grad
    w.grad.zero_()
    b.grad.zero_()

def about_python(text):
    with torch.no_grad():
        return torch.sigmoid(to_vector(text) @ w + b).item()

while True:
    text = input("Фраза > ")
    if text == "/exit":
        break
    p = about_python(text)
    answer = "про Python" if p > 0.5 else "не про Python"
    print(f"{answer} (уверенность в Python: {p:.0%})\n")