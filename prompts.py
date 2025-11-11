from langchain.prompts import PromptTemplate

intent_prompt = PromptTemplate.from_template(
    """Classify this query into one of these: 'summary', 'explanation', 'latest_info'.
    Query: {query}
    Intent:"""
)
