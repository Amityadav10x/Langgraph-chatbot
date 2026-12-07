# LangGraph chatbot experiments

A collection of Python and Streamlit examples exploring conversation memory, streaming, tool calls and PDF retrieval with local Ollama models.

## 🚀 Start with the basic chat

Install Python and Ollama, start Ollama, then run these commands in a fresh Python environment.

```bash
git clone https://github.com/Amityadav10x/Langgraph-chatbot.git
cd Langgraph-chatbot
python -m pip install streamlit langgraph langchain-core langchain-ollama
ollama pull phi3
python -m streamlit run streamlit_frontend.py
```

Ask a question and follow up in the same conversation. The basic backend stores messages in memory, so restarting the process clears that state. It also runs a sample greeting when imported.

## 📂 Choose an example

| Example | Entry point | Implementation |
| --- | --- | --- |
| Basic chat | [Streamlit UI](streamlit_frontend.py) | [Graph and in-memory checkpoints](langgraph_backend.py) |
| Streaming and threads | [Threaded UI](streaming_frontend_threading.py) | Reuses the basic graph |
| Tools and saved sessions | [Database UI](streamlit_frontend_database.py) | [Tool routing and SQLite](langgraph_tool_backend.py) |
| PDF retrieval | [Document chat UI](langgraph_rag_frontend.py) | [PDF ingestion, FAISS and retrieval tools](langgraph_rag_backend.py) |
| Human interaction | [Frontend](hitl_frontend.py) | [Backend](hitl_backend.py) |
| Model Context Protocol | [MCP client](chatbot_mcp.py) | [Math server](math_server.py) |

## 🛠️ Explore PDF retrieval

The retrieval example uses `mxbai-embed-large` for embeddings and `phi3` for chat. Install the additional dependencies and launch the document interface.

```bash
python -m pip install langgraph-checkpoint-sqlite langchain-community langchain-text-splitters faiss-cpu pypdf python-dotenv requests ddgs duckduckgo-search
ollama pull mxbai-embed-large
python -m streamlit run langgraph_rag_frontend.py
```

Use a short PDF with an easily checked passage. Ask a question about the passage and compare the answer with the source. Tool execution depends on the installed model and integrations supporting tool calls. Package versions are unpinned.

## 🏗️ How the graph works

The basic graph passes the message history to Ollama and appends the response. In the tool-enabled examples, conditional routing can send a tool request to a tool node and feed the result back into the conversation. SQLite checkpoints support saved conversation state. The MCP example has separate client and server dependencies and configuration.

[License](LICENSE)

---

**Amit Yadav** · [Portfolio](https://amityadav-portfolio.vercel.app/) · [LinkedIn](https://www.linkedin.com/in/yadavamit10x) · [GitHub](https://github.com/Amityadav10x)
