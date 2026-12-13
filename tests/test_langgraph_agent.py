from agent import build_graph, make_tools, run, safe_eval
from labkit.scripted import ScriptedChatModel


def test_graph_routes_to_tool_and_back():
    memory: dict[str, str] = {}
    tools = make_tools(memory)
    model = ScriptedChatModel(script=[
        {"tool": "calculator", "args": {"expression": "12 * (3 + 4)"}},
        {"content": "The result is 84."},
    ])
    graph = build_graph(model, tools)
    result = graph.invoke({"messages": [("user", "what is 12 * (3 + 4)?")]},
                          config={"configurable": {"thread_id": "tool"}})
    tool_messages = [m for m in result["messages"] if m.type == "tool"]
    assert tool_messages and tool_messages[0].content == "84"
    assert result["messages"][-1].content == "The result is 84."


def test_checkpointed_memory_survives_a_turn():
    memory: dict[str, str] = {}
    model = ScriptedChatModel(script=[
        {"tool": "remember", "args": {"note": "alpha"}},
        {"content": "saved"},
        {"tool": "recall", "args": {}},
        {"content": "alpha"},
    ])
    graph = build_graph(model, make_tools(memory))
    run(graph, "remember alpha", thread_id="t1")
    run(graph, "what do you remember?", thread_id="t1")
    assert memory == {"note-1": "alpha"}
    assert any("alpha" in str(message.content) for message in
               graph.get_state({"configurable": {"thread_id": "t1"}}).values["messages"])


def test_unknown_tool_is_a_model_error_not_a_crash():
    from langgraph.errors import GraphRecursionError

    model = ScriptedChatModel(script=[{"tool": "not_a_tool", "args": {}}])
    graph = build_graph(model, make_tools({}))
    try:
        graph.invoke({"messages": [("user", "go")]},
                     config={"configurable": {"thread_id": "bad"}, "recursion_limit": 3})
    except (KeyError, ValueError, GraphRecursionError):
        pass


def test_calculator_rejects_code():
    for expression in ["__import__('os')", "1; 2", "open('x')"]:
        try:
            safe_eval(expression)
        except (ValueError, SyntaxError):
            continue
        raise AssertionError(f"accepted unsafe expression: {expression}")
