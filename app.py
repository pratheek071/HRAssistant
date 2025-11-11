import streamlit as st
from graph import build_graph

st.set_page_config(page_title="HR Workflow with LangGraph", layout="centered")

st.title("🧠 AI HR Workflow Assistant")
st.write("Simulate a multi-agent decision flow based on candidate input.")

user_input = st.text_area("Enter candidate profile or resume summary:")

if st.button("Run Workflow") and user_input:
    graph = build_graph()
    result = graph.invoke({"input": user_input})
    st.success("✅ Final Decision:")
    st.code(result["decision"])
