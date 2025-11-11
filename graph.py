from transformers import pipeline
from langchain_community.llms import HuggingFacePipeline
from langchain_core.runnables import RunnableLambda
from typing import TypedDict
from langgraph.graph import StateGraph, END

# Define state schema
class GraphState(TypedDict):
    input: str
    decision: str

# ✅ Load local model
text2text = pipeline("text2text-generation", model="google/flan-t5-small", max_length=256)
llm = HuggingFacePipeline(pipeline=text2text)

# Nodes
def categorize_experience_node(state):
    user_input = state["input"]
    decision = llm.invoke(f"Categorize the experience level from the input: '{user_input}'")
    return {"input": user_input, "decision": decision}


def assess_skills_node(state):
    experience = state["decision"]
    user_input = state["input"]
    response = llm.invoke(
        f"""Based on experience '{experience}' and input '{user_input}', 
        decide one of the following actions for AI and ML Engineer having knowledge on deep learning, neural network concepts, generative ai ONLY (respond with exact string): 
        escalate_to_recruiter, reject_application, schedule_hr_interview"""
    )
    result = response.strip().lower()

    # Clean and enforce
    if "escalate" in result:
        return {"input": user_input, "decision": "escalate_to_recruiter"}
    elif "reject" in result:
        return {"input": user_input, "decision": "reject_application"}
    elif "schedule" in result or "interview" in result:
        return {"input": user_input, "decision": "schedule_hr_interview"}
    else:
        raise ValueError(f"Unexpected model output: {result}")


def escalate_node(state):
    return {"input": state["input"], "decision": "Escalated to recruiter"}

def reject_node(state):
    return {"input": state["input"], "decision": "Application rejected"}

def schedule_node(state):
    return {"input": state["input"], "decision": "HR interview scheduled"}

# Build the graph
def build_graph():
    graph_builder = StateGraph(GraphState)

    graph_builder.add_node("categorize_experience", RunnableLambda(categorize_experience_node))
    graph_builder.add_node("assess_skills", RunnableLambda(assess_skills_node))
    graph_builder.add_node("escalate_to_recruiter", RunnableLambda(escalate_node))
    graph_builder.add_node("reject_application", RunnableLambda(reject_node))
    graph_builder.add_node("schedule_hr_interview", RunnableLambda(schedule_node))

    graph_builder.set_entry_point("categorize_experience")
    graph_builder.add_edge("categorize_experience", "assess_skills")
    graph_builder.add_conditional_edges(
        "assess_skills",
        lambda state: state["decision"],
        {
            "escalate_to_recruiter": "escalate_to_recruiter",
            "reject_application": "reject_application",
            "schedule_hr_interview": "schedule_hr_interview",
        }
    )

    graph_builder.add_edge("escalate_to_recruiter", END)
    graph_builder.add_edge("reject_application", END)
    graph_builder.add_edge("schedule_hr_interview", END)

    return graph_builder.compile()
