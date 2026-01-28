from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import List
from .state import AgentState, PlanStep

class Plan(BaseModel):
    """Plan to follow."""
    steps: List[str] = Field(description="List of steps to follow, in order.")

parser = PydanticOutputParser(pydantic_object=Plan)

planner_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert planner. Given a user objective, create a step-by-step plan to achieve it. "
               "Focus on using the available tools: Calculator, RAG Search.\n"
               "{format_instructions}"),
    ("user", "{input}")
]).partial(format_instructions=parser.get_format_instructions())

from src.utils.config import Config

llm = ChatOpenAI(
    model=Config.LLM_MODEL, 
    temperature=0,
    api_key=Config.API_KEY,
    base_url=Config.BASE_URL
)
# Using standard chain with parser instead of with_structured_output to improve compatibility
planner = planner_prompt | llm | parser

def plan_node(state: AgentState):
    print("--- PLANNER ---")
    result = planner.invoke({"input": state["input"]})
    
    plan_steps = [
        {"step": i+1, "description": step, "status": "pending"} 
        for i, step in enumerate(result.steps)
    ]
    
    return {"plan": plan_steps}
