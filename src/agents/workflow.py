from langgraph.graph import StateGraph, END
from .state import AgentState
from .planner import plan_node
from .executor import execute_node

def should_continue(state: AgentState):
    plan = state["plan"]
    # Check if any step is pending
    if any(step["status"] == "pending" for step in plan):
        return "executor"
    return END

def create_graph():
    workflow = StateGraph(AgentState)
    
    workflow.add_node("planner", plan_node)
    workflow.add_node("executor", execute_node)
    
    workflow.set_entry_point("planner")
    
    workflow.add_edge("planner", "executor")
    
    workflow.add_conditional_edges(
        "executor",
        should_continue,
        {
            "executor": "executor",
            END: END
        }
    )
    
    return workflow.compile()

if __name__ == "__main__":
    app = create_graph()
    # Test
    # app.invoke({"input": "Calculate 25 * 4 and then search for 'LangGraph tutorial'"})
