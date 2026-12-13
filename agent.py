"""A real LangGraph agent: tools, conditional routing, and a checkpointer.

`build_graph` takes any chat model, so the same graph runs on a scripted model
in tests and a hosted model in production.
"""

from __future__ import annotations

import ast
import operator
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from labkit.scripted import ScriptedChatModel

SYSTEM = (
    "You are a small operations agent. Use a tool when arithmetic or unit conversion "
    "is needed. Keep answers to one sentence. Call recall before claiming you remember."
)

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg}


def safe_eval(expression: str) -> float:
    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError(f"unsupported expression: {ast.dump(node)}")

    return walk(ast.parse(expression, mode="eval"))


UNITS = {"km": 1000, "m": 1, "cm": 0.01, "mile": 1609.344, "ft": 0.3048}


def make_tools(memory: dict[str, str]):
    @tool
    def calculator(expression: str) -> str:
        """Evaluate a basic arithmetic expression such as 12 * (3 + 4)."""
        try:
            return str(safe_eval(expression))
        except (ValueError, SyntaxError, ZeroDivisionError) as exc:
            return f"error: {exc}"

    @tool
    def convert_units(value: float, from_unit: str, to_unit: str) -> str:
        """Convert a length between km, m, cm, mile, and ft."""
        if from_unit not in UNITS or to_unit not in UNITS:
            return f"error: units must be one of {sorted(UNITS)}"
        metres = value * UNITS[from_unit]
        return f"{metres / UNITS[to_unit]:.4g} {to_unit}"

    @tool
    def remember(note: str) -> str:
        """Store a short note for later turns."""
        key = f"note-{len(memory) + 1}"
        memory[key] = note
        return f"saved {key}"

    @tool
    def recall() -> str:
        """Read notes stored earlier in this session."""
        return "; ".join(f"{key}: {value}" for key, value in memory.items()) or "no notes"

    return [calculator, convert_units, remember, recall]


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]


def build_graph(model, tools: list[Any], checkpointer: MemorySaver | None = None):
    def assistant(state: State) -> dict:
        reply = model.invoke([SystemMessage(content=SYSTEM), *state["messages"]])
        return {"messages": [reply]}

    graph = StateGraph(State)
    graph.add_node("assistant", assistant)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "assistant")
    graph.add_conditional_edges("assistant", tools_condition)
    graph.add_edge("tools", "assistant")
    return graph.compile(checkpointer=checkpointer or MemorySaver())


def build_model(script: list[dict] | None = None):
    """Scripted by default; use a hosted model when a key is configured."""
    import os

    if os.environ.get("OPENAI_API_KEY"):
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"), temperature=0)
    return ScriptedChatModel(script=script or [{"content": "ready"}])


def run(graph, text: str, thread_id: str = "demo") -> str:
    result = graph.invoke({"messages": [("user", text)]},
                          config={"configurable": {"thread_id": thread_id}})
    return result["messages"][-1].content
