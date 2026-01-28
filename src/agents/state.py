from typing import List, TypedDict, Annotated
import operator

class PlanStep(TypedDict):
    step: int
    description: str
    status: str # 'pending', 'complete'

class AgentState(TypedDict):
    input: str
    plan: List[PlanStep]
    past_steps: Annotated[List[tuple], operator.add]
    response: str
