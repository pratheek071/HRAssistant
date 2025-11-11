from huggingface_hub import InferenceClient
from dotenv import load_dotenv
import os
from langchain.tools import DuckDuckGoSearchRun
from langchain.document_loaders import WebBaseLoader
from langchain.chains.summarize import load_summarize_chain
from langchain.chat_models import ChatOpenAI

load_dotenv()
search = DuckDuckGoSearchRun()
HUGGINGFACEHUB_API_TOKEN = os.getenv("Hugging_Face_Api")

client = InferenceClient(
    model="HuggingFaceTB/SmolLM3-3B",  # You can change this
    token=HUGGINGFACEHUB_API_TOKEN
)

def web_search(query):
    return search.run(query)

def summarize_url(url):
    try:
        loader = WebBaseLoader(url)
        docs = loader.load()
        chain = load_summarize_chain(ChatOpenAI(), chain_type="map_reduce")  # fallback
        return chain.run(docs)
    except:
        return "Could not summarize. Try a different URL."

def hf_chat(query, history=None):
    prompt = query
    if history:
        past = "\n".join([
            f"User: {m.content}" if m.type == "human" else f"AI: {m.content}" for m in history
        ])
        prompt = past + "\nUser: " + query
    return client.text_generation(prompt, max_new_tokens=300, temperature=0.7)