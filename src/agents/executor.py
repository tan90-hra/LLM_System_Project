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
    
    # Find next pending step
    next_step = next((step for step in plan if step["status"] == "pending"), None)
    
    if not next_step:
        return {"response": "All steps completed."}
        
    print(f"Executing Step: {next_step['description']}")
    
    # Execute step
    # Note: AgentExecutor expects 'input' or dict with input key, but we defined prompt with 'task'
    # The default agent prompt usually expects 'input'. 
    # Let's map 'task' to the input key expected by the agent prompt we constructed.
    
    try:
        result = agent_executor.invoke({"task": next_step["description"]})
        output = result["output"]
    except Exception as e:
        output = f"Error executing step: {str(e)}"
    
    # Update plan status
    next_step["status"] = "complete"
    
    # Store result
    return {
        "plan": plan, # Updated plan
        "past_steps": [(next_step["description"], output)]
    }
