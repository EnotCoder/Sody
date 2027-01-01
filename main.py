import shutil
import subprocess
import sys
import time

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

import ollama
from ollama import chat
from ollama import list as ollama_list

def choose_model(current):
    names = [m.model for m in ollama_list().models]
    if not names:
        console.print("[red]Нет установленных моделей[/red]")
        return current
    for i, name in enumerate(names, 1):
        mark = " (текущая)" if name == current else ""
        console.print(f"{i}. {name}{mark}")
    choice = console.input("Номер модели > ").strip()
    if choice.isdigit() and 1 <= int(choice) <= len(names):
        return names[int(choice) - 1]
    console.print("[yellow]Отмена, модель не изменена[/yellow]")
    return current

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


console = Console()

ensure_server()
MODEL = pick_model()
console.print(f"\n[bold green]Использую модель:[/bold green] {MODEL}\n")

messages = []
while True:
    text = console.input("[bold cyan]You > [/bold cyan]")
    
    if text == "/exit":
        break
    if text == "/model":
        MODEL = choose_model(MODEL)
        console.print(f"Теперь используется: {MODEL}\n")
        continue

    messages.append({"role": "user", "content": text})

    with console.status("[bold yellow]Думаю...[/bold yellow]"):
        r = chat(model=MODEL, messages=messages)

    answer = r.message.content
    messages.append({"role": "assistant", "content": answer})
    console.print(Panel(Markdown(answer), title="Ai bot", border_style="magenta"))