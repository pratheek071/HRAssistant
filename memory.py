from langchain.memory import ConversationBufferMemory
from langchain.prompts import MessagesPlaceholder

# Shared memory for LangChain
memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
