from mcp.server.fastmcp import FastMCP
from src.tools.definitions import calculator, rag_search

# Create an MCP server
mcp = FastMCP("AgentTools")

# Register tools
@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers"""
    return a + b

@mcp.tool()
def search_knowledge(query: str) -> str:
    """Search the internal knowledge base"""
    return rag_search.invoke(query)

if __name__ == "__main__":
    mcp.run()
