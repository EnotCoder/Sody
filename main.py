import shutil
import subprocess
import sys
import time

import ollama
from ollama import chat


def server_running() -> bool:
    try:
        ollama.list()
        return True
    except Exception:
        return False


def ensure_server():
    if server_running():
        return
    if shutil.which("ollama") is None:
        print("Ollama не установлен. Установите: https://ollama.com/download")
        sys.exit(1)
    print("Запускаю сервер Ollama...")
    subprocess.Popen(
        ["ollama", "serve"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(30):
        if server_running():
            return
        time.sleep(1)
    print("Не удалось запустить сервер Ollama.")
    sys.exit(1)


def pick_model() -> str:
    running = ollama.ps().models
    if running:
        return running[0].model
    installed = ollama.list().models
    if installed:
        return installed[0].model
    print("Нет установленных моделей. Скачайте любую, например:")
    print("  ollama pull llama3.2:3b")
    sys.exit(1)


ensure_server()
MODEL = pick_model()
print(f"\nИспользую модель: {MODEL}\n")

messages = []
while True:
    text = input("You > ")
    print("\n")
    if text == "/exit":
        break
    messages.append({"role": "user", "content": text})
    r = chat(model=MODEL, messages=messages)
    print("Ai bot > ", r.message.content)
    print("\n")

