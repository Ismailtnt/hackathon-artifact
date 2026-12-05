from threading import RLock

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.agent.nodes import extract_turn, prepare, respond
from src.agent.routing import after_extraction
from src.agent.state import AgentState
from src.offline import OfflineExtractor

_THREAD_LOCKS = tuple(RLock() for _ in range(32))


def build_graph(extractor=None, bank=None):
    builder = StateGraph(AgentState)
    builder.add_node("prepare", prepare)
    actual = extractor if extractor is not None else OfflineExtractor()

    def extraction(state):
        return extract_turn(state, actual)

    builder.add_node("extract", extraction)
    builder.add_node("respond", respond)
    builder.add_edge(START, "prepare")
    builder.add_edge("prepare", "extract")
    if bank is None:
        builder.add_edge("extract", "respond")
    else:
        builder.add_node("bank", bank)
        builder.add_conditional_edges("extract", after_extraction, {"bank": "bank", "respond": "respond"})
        builder.add_edge("bank", "respond")
    builder.add_edge("respond", END)
    return builder.compile(checkpointer=InMemorySaver())


def turn(graph, thread_id, message, today=None):
    if not thread_id:
        raise ValueError("A conversation ID is required.")
    config = {"configurable": {"thread_id": thread_id}}
    # A thread's reference date is set once so corrections and relative dates
    # keep the same interpretation throughout the declaration.
    data = {"message": message}
    with _THREAD_LOCKS[hash(thread_id) % len(_THREAD_LOCKS)]:
        stored = graph.get_state(config).values
        if today and not stored.get("today"):
            data["today"] = today
        return graph.invoke(data, config)
