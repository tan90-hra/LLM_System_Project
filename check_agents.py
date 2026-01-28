try:
    from langchain.agents import create_tool_calling_agent
    print("create_tool_calling_agent: FOUND")
except ImportError:
    print("create_tool_calling_agent: MISSING")

try:
    from langchain.agents import create_openai_tools_agent
    print("create_openai_tools_agent: FOUND")
except ImportError:
    print("create_openai_tools_agent: MISSING")

try:
    from langchain.agents import create_openai_functions_agent
    print("create_openai_functions_agent: FOUND")
except ImportError:
    print("create_openai_functions_agent: MISSING")

try:
    from langchain.agents import initialize_agent
    print("initialize_agent: FOUND")
except ImportError:
    print("initialize_agent: MISSING")
