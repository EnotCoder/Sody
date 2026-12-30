from ollama import chat

messages = []
while True:
    text = input("Вы: ")
    if text == "/exit":
        break
    messages.append({"role": "user", "content": text})
    r = chat(model="qwen3:8b", messages=messages)
    print("Qwen:", r.message.content)
    messages.append(r.message)
