import random
import re

import torch
import torch.nn.functional as F


# 1. Training examples: 1 = about Python, 0 = not about Python
data = [
    # About Python
    ("how to install a library with pip", 1),
    ("I wrote a function and a list in python", 1),
    ("an error in a for loop and a dictionary", 1),
    ("I ran a script inside a venv", 1),
    ("how does a decorator work in python", 1),
    ("I fixed an error in the function code", 1),
    ("I wrote a python script to parse a website", 1),
    ("what is a list comprehension in python", 1),
    ("I imported numpy and created an array", 1),
    ("a class inherits methods in python", 1),
    ("the traceback showed an error in my code", 1),
    ("I updated pip and installed requests", 1),
    ("how to read a file with open in python", 1),
    ("a lambda function inside sorted", 1),
    ("I created a virtual environment for my project", 1),
    ("the pandas library reads a csv file", 1),
    ("pytorch trains a neural network with tensors", 1),
    ("how to write a while loop in python", 1),
    ("indentation matters in python code", 1),
    ("I wrote tests using pytest", 1),
    ("try except catches an exception", 1),
    ("an f string inserts a variable into text", 1),
    ("django and flask are python frameworks", 1),
    ("a dictionary stores keys and values", 1),
    ("I ran python3 main.py in the terminal", 1),
    ("a variable in python needs no type annotation", 1),
    ("how to parse json in python", 1),
    ("the append method adds an item to a list", 1),
    ("I installed dependencies from requirements txt", 1),
    ("a function sends a value back using return", 1),
    ("jupyter notebook runs code cells", 1),
    ("a list slice takes some of the elements", 1),
    ("how to import my own module in python", 1),
    ("my script crashed with an import error", 1),
    ("I wrote a telegram bot in python", 1),
    ("pip install cannot find the package", 1),
    ("tuples and sets in python", 1),
    ("asyncio runs asynchronous functions", 1),
    ("I defined a class with an init method", 1),
    ("I debugged my python program using print", 1),

    # Not about Python
    ("I cooked soup and baked bread", 0),
    ("we played football yesterday", 0),
    ("I bought tickets for a trip to the sea", 0),
    ("I watched a new movie at the cinema", 0),
    ("the python swallowed a rabbit in its enclosure", 0),
    ("a python is a snake that lives in the jungle", 0),
    ("monty python made british comedy shows", 0),
    ("I bought a new laptop for work", 0),
    ("I wrote a letter to my boss", 0),
    ("there is an error in the accounting report", 0),
    ("I installed a new kitchen door", 0),
    ("tomorrow I will visit my grandmother", 0),
    ("we went camping with a tent", 0),
    ("the cat sleeps on the sofa all day", 0),
    ("I bought milk and eggs at the store", 0),
    ("it is raining heavily outside", 0),
    ("she joined an evening yoga class", 0),
    ("I am reading a book about history", 0),
    ("we ordered pizza for dinner", 0),
    ("I repaired my bike and rode through the park", 0),
    ("I wrote a poem about spring", 0),
    ("the washing machine finished its cycle", 0),
    ("we saw snakes and crocodiles at the zoo", 0),
    ("the shopping list is on the table", 0),
    ("the function of a doctor is to help patients", 0),
    ("an english dictionary is on the shelf", 0),
    ("our school class is going on a trip", 0),
    ("the space station module returned to earth", 0),
    ("the public library closes at eight", 0),
    ("a famous writer wrote the movie script", 0),
    ("the key to my apartment is in my pocket", 0),
    ("I played a new song on the guitar", 0),
    ("the doctor gave me a prescription", 0),
    ("the plane landed at the airport on time", 0),
    ("we bought a new sofa for the living room", 0),
    ("our team won the basketball game", 0),
    ("I water the flowers on the windowsill", 0),
    ("we had soup and salad for lunch", 0),
    ("the bathroom repairs took two weeks", 0),
    ("my friends invited me to a birthday party", 0),
    ("we walked along the river in the evening", 0),
]


# 2. Split text into lowercase words
def tokenize(text):
    return re.findall(r"\w+", text.lower())


# 3. Shuffle the examples and split them into two groups
random.seed(0)
random.shuffle(data)

split = int(len(data) * 0.8)

train_data = data[:split]
test_data = data[split:]


# 4. Build a vocabulary using only the training examples
words = sorted({
    word
    for text, _ in train_data
    for word in tokenize(text)
})

word_to_id = {
    word: index
    for index, word in enumerate(words)
}


# 5. Turn a phrase into a vector of zeros and ones
def to_vector(text):
    vector = torch.zeros(len(words))

    for word in tokenize(text):
        if word in word_to_id:
            index = word_to_id[word]
            vector[index] = 1.0

    return vector


# 6. Turn examples into input and target tensors
def make_xy(examples):
    X = torch.stack([
        to_vector(text)
        for text, _ in examples
    ])

    y = torch.tensor([
        float(label)
        for _, label in examples
    ])

    return X, y


X_train, y_train = make_xy(train_data)
X_test, y_test = make_xy(test_data)


# 7. Create the model parameters
w = torch.zeros(len(words), requires_grad=True)
b = torch.tensor(0.0, requires_grad=True)

learning_rate = 0.5
l2 = 0.01


# 8. Train the model
for step in range(500):
    logits = X_train @ w + b

    classification_loss = F.binary_cross_entropy_with_logits(
        logits,
        y_train,
    )

    regularization_loss = l2 * (w ** 2).sum()
    loss = classification_loss + regularization_loss

    loss.backward()

    with torch.no_grad():
        w -= learning_rate * w.grad
        b -= learning_rate * b.grad

    w.grad.zero_()
    b.grad.zero_()


# 9. Calculate the fraction of correct predictions
def accuracy(X, y):
    with torch.no_grad():
        probabilities = torch.sigmoid(X @ w + b)
        predictions = (probabilities > 0.5).float()
        correct = (predictions == y).float()

        return correct.mean().item()


print(
    f"Examples: {len(data)} "
    f"(training: {len(train_data)}, test: {len(test_data)})"
)
print(f"Vocabulary size: {len(words)} words")
print(f"Training accuracy: {accuracy(X_train, y_train):.0%}")
print(f"Test accuracy: {accuracy(X_test, y_test):.0%}")


# 10. Show the words with the lowest and highest weights
weighted_words = sorted(zip(w.tolist(), words))

negative_words = [
    word for weight, word in weighted_words[:8]
]

positive_words = [
    word for weight, word in weighted_words[-8:]
]

print("\nWords pointing away from Python:", negative_words)
print("Words pointing toward Python:", positive_words)


# 11. Predict a score for a new phrase
def about_python(text):
    with torch.no_grad():
        vector = to_vector(text)
        logit = vector @ w + b
        probability = torch.sigmoid(logit)

        return probability.item()


# 12. Read phrases from the terminal
print("\nEnter a phrase in English.")
print("Type /exit to quit.\n")

while True:
    text = input("Phrase > ")

    if text == "/exit":
        break

    probability = about_python(text)

    if probability > 0.5:
        answer = "About Python"
    else:
        answer = "Not about Python"

    print(f"{answer} (Python score: {probability:.0%})\n")