# Sody

![prev](img/prev.png)

A simple console chat with a local LLM, written in Python. It runs through [Ollama](https://ollama.com), so it needs no internet connection and no API keys. The conversation is kept in memory, so the model remembers the context of the dialogue.

## Requirements

- Python 3.10 or newer
- Ollama
- About 2 GB of free disk space for the model

## Installation

### 1. Install Ollama

Linux:

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

On Arch Linux you can install it from the repositories:

```bash
sudo pacman -S ollama        # CPU
sudo pacman -S ollama-cuda   # NVIDIA
```

macOS and Windows: download the installer at https://ollama.com/download

### 2. Start the Ollama server

```bash
sudo systemctl enable --now ollama
```

If there is no system service, start it manually in a separate terminal:

```bash
ollama serve
```

### 3. Download the model

```bash
ollama pull llama3.2:3b
```

### 4. Clone the project and install dependencies

```bash
git clone git@github.com:EnotCoder/Sody.git
cd Sody
python3 -m venv .venv
source .venv/bin/activate
pip install ollama
```

On Windows, activate the environment with `.venv\Scripts\activate`.

## Usage

```bash
python3 main.py
```

Type your messages after the `Вы:` prompt. Enter `/exit` to quit.

## How it works

- All messages are stored in the `messages` list with the roles `user` and `assistant`.
- On every request, the `ollama` library sends the whole list to the local server (`localhost:11434`).
- The model's reply is appended to the history, so the dialogue keeps its context.

## Changing the model

Edit the model name in `main.py`:

```python
r = chat(model="llama3.2:3b", messages=messages)
```

Other options: `gemma3:1b` (lighter), `qwen3:8b` (smarter, but heavier). Each one must be downloaded first with `ollama pull`. `ollama list` shows the installed models.

## Troubleshooting

| Error | Cause and fix |
|---|---|
| Connection error | The server is not running. Run `ollama serve` |
| `model not found (404)` | The model is not downloaded. Run `ollama pull <model>` |
| Slow responses | The model is running on the CPU. Check `ollama ps` or use a smaller model |
