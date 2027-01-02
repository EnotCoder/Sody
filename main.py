import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import ollama
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel


console = Console()

SESSIONS_FOLDER = Path(__file__).resolve().parent / "sessions"


def server_running():
    try:
        ollama.list()
        return True
    except Exception:
        return False


def ensure_server():
    if server_running():
        return

    if shutil.which("ollama") is None:
        console.print("[red]Ollama не установлен.[/red]")
        console.print("Установите: https://ollama.com/download")
        sys.exit(1)

    console.print("[yellow]Запускаю сервер Ollama...[/yellow]")

    try:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as error:
        console.print("[red]Не удалось запустить Ollama.[/red]")
        console.print(str(error), markup=False)
        sys.exit(1)

    for _ in range(30):
        if server_running():
            return

        time.sleep(1)

    console.print("[red]Не удалось подключиться к серверу Ollama.[/red]")
    sys.exit(1)


def pick_model():
    installed = ollama.list().models

    if not installed:
        console.print("[red]Нет установленных моделей.[/red]")
        console.print("Скачайте модель, например:")
        console.print("  ollama pull llama3.2:3b")
        sys.exit(1)

    installed_names = [model.model for model in installed]
    running = ollama.ps().models

    for model in running:
        if model.model in installed_names:
            return model.model

    return installed_names[0]


def choose_model(current):
    try:
        names = [model.model for model in ollama.list().models]
    except Exception as error:
        console.print("[red]Не удалось получить список моделей.[/red]")
        console.print(str(error), markup=False)
        return current

    if not names:
        console.print("[red]Нет установленных моделей.[/red]")
        return current

    console.print("\nДоступные модели:")

    for number, name in enumerate(names, start=1):
        mark = " (текущая)" if name == current else ""
        console.print(f"{number}. {name}{mark}", markup=False)

    choice = console.input("\nНомер модели > ").strip()

    if choice.isdigit():
        index = int(choice) - 1

        if 0 <= index < len(names):
            return names[index]

    console.print("[yellow]Отмена, модель не изменена.[/yellow]")
    return current


def save_session(messages):
    SESSIONS_FOLDER.mkdir(exist_ok=True)

    number = 1

    while True:
        file_path = SESSIONS_FOLDER / f"session_{number}.json"

        try:
            file = file_path.open("x", encoding="utf-8")
        except FileExistsError:
            number += 1
            continue

        break

    try:
        with file:
            json.dump(
                messages,
                file,
                ensure_ascii=False,
                indent=4,
            )
    except Exception:
        # Не оставляем незавершённый файл при ошибке записи.
        file_path.unlink(missing_ok=True)
        raise

    return file_path


def save_and_exit(messages):
    if not messages:
        console.print("[yellow]Переписка пустая — сохранять нечего.[/yellow]")
        return True

    try:
        file_path = save_session(messages)
    except OSError as error:
        console.print("[red]Не удалось сохранить переписку.[/red]")
        console.print(str(error), markup=False)
        console.print("[yellow]Выход отменён. Попробуйте /exit ещё раз.[/yellow]")
        return False

    console.print("[green]Переписка сохранена:[/green]")
    console.print(str(file_path), markup=False)

    return True


def main():
    ensure_server()

    try:
        model = pick_model()
    except Exception as error:
        console.print("[red]Не удалось выбрать модель.[/red]")
        console.print(str(error), markup=False)
        return

    console.print("\n[bold green]Использую модель:[/bold green]")
    console.print(model, markup=False)
    console.print("\nКоманды: /model — сменить модель, /exit — сохранить и выйти\n")

    messages = []

    while True:
        text = console.input("[bold cyan]You > [/bold cyan]").strip()

        if not text:
            continue

        if text == "/exit":
            if save_and_exit(messages):
                break

            continue

        if text == "/model":
            model = choose_model(model)
            console.print("\n[green]Теперь используется:[/green]")
            console.print(model, markup=False)
            console.print()
            continue

        messages.append({
            "role": "user",
            "content": text,
        })

        try:
            with console.status("[bold yellow]Думаю...[/bold yellow]"):
                response = ollama.chat(
                    model=model,
                    messages=messages,
                )
        except Exception as error:
            # Убираем сообщение, на которое не удалось получить ответ.
            messages.pop()

            console.print("[red]Ошибка при запросе к Ollama.[/red]")
            console.print(str(error), markup=False)
            continue

        answer = response.message.content or ""

        messages.append({
            "role": "assistant",
            "content": answer,
        })

        console.print(
            Panel(
                Markdown(answer),
                title="AI bot",
                border_style="magenta",
            )
        )


if __name__ == "__main__":
    main()