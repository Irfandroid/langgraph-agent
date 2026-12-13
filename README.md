# LangGraph agent

A state graph with tools, conditional routing, and checkpointed memory.

## Run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py          # http://127.0.0.1:8794
pytest -q
```

## What it shows

- Assistant node, tool node, and a conditional edge between them.
- Safe arithmetic via AST, unit conversion, remember, recall.
- MemorySaver keeps state per thread.
- A scripted model drives the graph offline; a hosted model can replace it.

## Result

| Metric | Value |
|---|---|
| Graph | assistant ↔ tools |
| Memory | MemorySaver |
| Tools | 4 |
| Model | local rules |

Part of [AI Portfolio Lab](https://github.com/Irfandroid/ai-portfolio-lab). MIT licensed.
