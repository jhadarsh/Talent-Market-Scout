"""StateGraph assembly and small run helpers shared by the CLI, UI and tests."""
from __future__ import annotations

from typing import Optional

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore

from src import nodes
from src.state import AgentState


def build_graph(checkpointer=None, store=None):
    g = StateGraph(AgentState)
    g.add_node("intake", lambda state, config, *, store: nodes.intake_node(state, config, store=store))
    g.add_node("clarify", nodes.clarify_node)
    g.add_node("draft_plan", nodes.draft_plan_node)
    g.add_node("review_plan", nodes.review_plan_node)
    g.add_node("plan_and_fetch", nodes.plan_and_fetch_node)
    g.add_node("analyze_batch", nodes.analyze_batch_node)
    g.add_node("write_brief", nodes.write_brief_node)

    g.add_edge(START, "intake")
    g.add_conditional_edges("intake", nodes.should_clarify, ["clarify", "draft_plan"])
    g.add_edge("clarify", "draft_plan")
    g.add_edge("draft_plan", "review_plan")
    g.add_edge("review_plan", "plan_and_fetch")
    g.add_conditional_edges("plan_and_fetch", nodes.dispatch_after_fetch,
                            ["plan_and_fetch", "analyze_batch", "write_brief"])
    g.add_edge("analyze_batch", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or InMemorySaver(), store=store or InMemoryStore())


def run_config(thread_id: str, user_id: str = "default") -> dict:
    return {"configurable": {"thread_id": thread_id, "user_id": user_id}, "recursion_limit": 30}


def pending_interrupt(graph, config: dict) -> Optional[dict]:
    """Payload of the active interrupt on this thread, if any."""
    for task in graph.get_state(config).tasks:
        if task.interrupts:
            return task.interrupts[0].value
    return None
