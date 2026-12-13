"""LangGraph agent with tools and checkpointed memory.

Run: python app.py  ->  http://127.0.0.1:8794
"""

from __future__ import annotations

import re
import sys
import uuid
from pathlib import Path

from fastapi import FastAPI
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import agent  # noqa: E402
import ui  # noqa: E402
import weblab  # noqa: E402

REPO = "https://github.com/Irfandroid/ai-lab-langgraph-agent"
MEMORY: dict[str, str] = {}


def plan(text: str) -> dict:
    lowered = text.lower().strip()
    convert = re.search(r"convert\s+(-?\d+(?:\.\d+)?)\s+([a-z]+)\s+to\s+([a-z]+)", lowered)
    if convert:
        return {"tool": "convert_units", "args": {
            "value": float(convert.group(1)), "from_unit": convert.group(2),
            "to_unit": convert.group(3)}}
    if lowered.startswith("remember"):
        note = re.sub(r"^remember( that)?\s*", "", text, flags=re.I).strip()
        return {"tool": "remember", "args": {"note": note or text}}
    if "recall" in lowered or "what do you remember" in lowered:
        return {"tool": "recall", "args": {}}
    for match in re.finditer(r"[\d\s.+\-*/()^]{5,}", text):
        candidate = match.group(0).strip()
        if not re.search(r"[+\-*/^]", candidate):
            continue
        try:
            compile(candidate, "<expr>", "eval")
        except SyntaxError:
            continue
        return {"tool": "calculator", "args": {"expression": candidate}}
    return {}


class RuleChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "lab-rules"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        last = messages[-1]
        if getattr(last, "type", "") == "tool":
            name = getattr(last, "name", "")
            content = str(last.content)
            text = {"calculator": f"The answer is {content}.",
                    "convert_units": f"That is {content}.",
                    "remember": "Saved for this process.",
                    "recall": content}.get(name, content)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
        step = plan(str(last.content))
        if step:
            return ChatResult(generations=[ChatGeneration(message=AIMessage(
                content="",
                tool_calls=[{"name": step["tool"], "args": step["args"],
                             "id": f"call_{uuid.uuid4().hex[:6]}", "type": "tool_call"}]))])
        return ChatResult(generations=[ChatGeneration(message=AIMessage(
            content="I can calculate, convert km/m/cm/mile/ft, remember a note, or recall notes. Try: convert 5 km to miles."))])


GRAPH = agent.build_graph(RuleChatModel(), agent.make_tools(MEMORY))


def handler(values: dict) -> dict:
    message = values["message"].strip()
    if not message:
        raise ValueError("Write a message first.")
    result = GRAPH.invoke({"messages": [("user", message)]},
                          config={"configurable": {"thread_id": "web"}})
    messages = result["messages"]
    turn_tools = [call["name"] for item in messages[-3:] for call in getattr(item, "tool_calls", []) or []]
    tool_html = " ".join(ui.badge(f"tool · {name}", "neutral") for name in turn_tools)
    reply = str(messages[-1].content)
    memory = ", ".join(f"{key}: {value}" for key, value in MEMORY.items()) or "empty"
    return {
        "result": f'<p>{tool_html}</p><p style="margin:10px 0 0;font-size:16px">{ui.esc(reply)}</p>'
                  f'<p class="small" style="margin-top:10px">Memory: {ui.esc(memory)}</p>',
        "note": "The graph is the same one used with a hosted model. Here a rule model drives it, so routing and memory are testable without an API key.",
    }


app: FastAPI = weblab.build_app(
    number="04", level="Intermediate", title="LangGraph agent",
    summary="A real state graph: an assistant node, a tool node, conditional routing, and a checkpointer that keeps conversation state. Ask for arithmetic, a unit conversion, or a note.",
    stack=["LangGraph", "tools", "checkpointer"],
    repo=REPO,
    fields=[{"name": "message", "label": "Message", "type": "textarea",
             "value": "12 * (3 + 4)", "rows": 3,
             "placeholder": "Try: convert 5 km to miles"}],
    handler=handler,
    evidence=[("Graph", "assistant ↔ tools"), ("Memory", "MemorySaver"), ("Tools", "4"), ("Model", "local rules")],
    note="Memory persists while this process runs. Restart the app and the thread starts clean.",
    action="Send to agent", port=8794,
)

if __name__ == "__main__":
    weblab.serve(app, 8794)
