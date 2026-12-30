from ollama import chat

messages = []
while True:
    text = input("You: ")
    if text == "/exit":
        break
    messages.append({"role": "user", "content": text})
    r = chat(model="llama3.2:1b", messages=messages)
    print("LLM model: ", r.message.content)
    messages.append(r.message)
