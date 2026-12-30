from ollama import chat

messages = []
while True:
    text = input("Вы: ")
    if text == "/exit":
        break
    messages.append({"role": "user", "content": text})
    r = chat(model="llama3.2:1b", messages=messages)
    print("Нейронка: ", r.message.content)
    messages.append(r.message)
