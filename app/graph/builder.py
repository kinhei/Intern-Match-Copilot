from collections.abc import Callable

from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph

from app.graph.response_formatters import format_response
from app.graph.nodes import (
    make_analyze_match_node,
    make_audit_evidence_node,
    make_generate_actions_node,
    make_rank_roles_node,
    make_revise_match_node,
    make_retrieve_candidate_evidence_node,
    make_retrieve_job_requirements_node,
)
from app.graph.supervisor import make_supervisor_node, route_next_agent
from app.graph.state import GraphState


def build_graph(
    retrieve_fn: Callable[[str, int], list[Document]],
    chat_fn: Callable[[str], str] | None = None,
    supervisor_chat_fn: Callable[[str], str] | None = None,
):
    """Compile the supervised Intern Match Copilot graph."""
    graph = StateGraph(GraphState)

    supervised_nodes = {
        "retrieve_candidate_evidence": make_retrieve_candidate_evidence_node(retrieve_fn),
        "retrieve_job_requirements": make_retrieve_job_requirements_node(retrieve_fn),
        "rank_roles": make_rank_roles_node(chat_fn),
        "analyze_match": make_analyze_match_node(chat_fn),
        "audit_evidence": make_audit_evidence_node(chat_fn),
        "revise_match": make_revise_match_node(chat_fn),
        "generate_actions": make_generate_actions_node(chat_fn),
        "format_response": format_response,
    }

    graph.add_node("supervisor", make_supervisor_node(supervisor_chat_fn))
    for agent_name, node in supervised_nodes.items():
        graph.add_node(agent_name, _trace_supervised_agent(agent_name, node))

    graph.add_edge(START, "supervisor")
    graph.add_conditional_edges(
        "supervisor",
        route_next_agent,
        {
            "retrieve_candidate_evidence": "retrieve_candidate_evidence",
            "retrieve_job_requirements": "retrieve_job_requirements",
            "rank_roles": "rank_roles",
            "analyze_match": "analyze_match",
            "audit_evidence": "audit_evidence",
            "revise_match": "revise_match",
            "generate_actions": "generate_actions",
            "format_response": "format_response",
            "__end__": END,
        },
    )
    for agent_name in supervised_nodes:
        graph.add_edge(agent_name, "supervisor")

    return graph.compile()


def _trace_supervised_agent(
    agent_name: str,
    node: Callable[[GraphState], GraphState],
) -> Callable[[GraphState], GraphState]:
    def traced_node(state: GraphState) -> GraphState:
        updates = node(state)
        completed_agents = [*state.get("completed_agents", []), agent_name]
        trace_entry = {
            "agent": agent_name,
            "status": "completed",
            "output_keys": sorted(updates),
        }
        return {
            **updates,
            "completed_agents": completed_agents,
            "agent_trace": [*state.get("agent_trace", []), trace_entry],
        }

    return traced_node
