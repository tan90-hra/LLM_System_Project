from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from src.tools.definitions import get_tools
from .state import AgentState
from src.utils.config import Config

# Dynamic imports for compatibility
try:
    from langchain.agents import AgentExecutor
except ImportError:
    try:
        from langchain.agents.agent import AgentExecutor
    except ImportError:
        try:
            from langchain_classic.agents.agent import AgentExecutor
        except ImportError:
            raise ImportError("Could not import AgentExecutor from langchain.agents, langchain.agents.agent, or langchain_classic.agents.agent")

try:
    from langchain.agents import create_tool_calling_agent
except ImportError:
    try:
        from langchain.agents import create_openai_tools_agent as create_tool_calling_agent
    except ImportError:
        try:
            from langchain.agents import create_openai_functions_agent as create_tool_calling_agent
        except ImportError:
            try:
                 from langchain_classic.agents.tool_calling_agent.base import create_tool_calling_agent
            except ImportError:
                 raise ImportError("Could not find a suitable create_*_agent function")

tools = get_tools()
llm = ChatOpenAI(
    model=Config.LLM_MODEL, 
    temperature=0,
    api_key=Config.API_KEY,
    base_url=Config.BASE_URL
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Execute the following task using the available tools."),
    ("user", "{task}"),
    ("placeholder", "{agent_scratchpad}"),
])

agent = create_tool_calling_agent(llm, tools, prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

def execute_node(state: AgentState):
    print("--- EXECUTOR ---")
    plan = state["plan"]
    
    # Find next pending step index
    next_step_index = next((i for i, step in enumerate(plan) if step["status"] == "pending"), None)
    
    if next_step_index is None:
        return {"response": "All steps completed."}
        
    next_step = plan[next_step_index]
    print(f"Executing Step: {next_step['description']}")
    
    # Execute step
    # Note: AgentExecutor expects 'input' or dict with input key, but we defined prompt with 'task'
    # The default agent prompt usually expects 'input'. 
    # Let's map 'task' to the input key expected by the agent prompt we constructed.
    
    task_input = next_step["description"]
    if "past_steps" in state and state["past_steps"]:
        past_results = "\n".join([f"Step: {s}\nResult: {r}" for s, r in state["past_steps"]])
        task_input = f"Previous Context:\n{past_results}\n\nCurrent Task: {task_input}"
    
    try:
        result = agent_executor.invoke({"task": task_input})
        output = result["output"]
    except Exception as e:
        output = f"Error executing step: {str(e)}"
    
    # Create a new plan list with updated status to ensure state update persists
    new_plan = [s.copy() for s in plan]
    new_plan[next_step_index]["status"] = "complete"
    
    # Store result
    return {
        "plan": new_plan, # Updated plan
        "past_steps": [(next_step["description"], output)]
    }
