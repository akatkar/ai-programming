# 🚀 AI Engineering Full Course - Projects & Code Examples

This repository contains **10 end-to-end AI Engineering projects** and code examples developed while completing the [**AI Engineering Full Course | 8+ Hours | LLMs, RAG, LangChain, LangGraph, AI Agents**](https://www.youtube.com/watch?v=WIW5hN-hApQ) by **NeonLearn**.

Each chapter/module is organized into its own dedicated directory (`ch01_*` through `ch10_*`) containing self-contained examples and scripts.

## 🛠️ Tech Stack & Tools

* **Language:** Python 3.14 (managed via `Pipenv`)
* **LLM Providers & APIs:** Groq (`langchain-groq`), OpenAI SDK, Hugging Face (`transformers`, `torch`, `langchain-huggingface`)
* **Embeddings & Document Processing:** Sentence Transformers (`all-MiniLM-L6-v2`), `pypdf`, `langchain-text-splitters`
* **Frameworks & Orchestration:** LangChain, LangGraph, Model Context Protocol (MCP)
* **Vector Database & Memory:** ChromaDB (`langchain-chroma`), PostgreSQL (`langgraph-checkpoint-postgres`), `InMemorySaver`
* **Data Validation & Utilities:** Pydantic, Tiktoken, Tavily Search (`langchain-tavily`), `python-dotenv`

## 🪐 Course Modules & Projects (The 10 Planets)

Throughout the course, 10 progressive modules were built—ranging from a basic streaming chatbot to complex multi-agent architectures:

### 1. 💬 Chatbot (`ch01_chatbot`)
* **Focus:** Building a streaming LLM chatbot from scratch using the Groq / OpenAI-compatible API.
* **Key Concepts:** LLM parameters, system roles, token counting and cost estimation (`tiktoken`), and context window management using *Sliding Window* and conversation *Summarization* strategies.

### 2. 🏷️ Classifier (`ch02_classifier`)
* **Focus:** Text classification and sentiment analysis using LLMs and local models.
* **Key Concepts:** Prompt-based sentiment analysis and zero-shot classification using local BERT / NLI (Natural Language Inference) models via Hugging Face `transformers` and `torch`.

### 3. 🧬 Embeddings & Semantic Search (`ch03_embeddings`)
* **Focus:** Converting text into vector representations and measuring semantic similarity.
* **Key Concepts:** Generating embeddings with `sentence-transformers` (`all-MiniLM-L6-v2`), calculating cosine similarity, and building a semantic search engine.

### 4. 📚 RAG (`ch04_rag`)
* **Focus:** Retrieval-Augmented Generation system for chatting with custom PDF documents.
* **Key Concepts:** Loading PDFs (`pypdf`), recursive text chunking (`langchain-text-splitters`), storing vectors in **ChromaDB** (`langchain-chroma`), chunk ID management, and grounded prompting with source citations.

### 5. 🤖 AI Agents (`ch05_agent`)
* **Focus:** Developing autonomous agents capable of interacting with external tools.
* **Key Concepts:** LangChain agent architecture, web search agents via `langchain-tavily`, custom tool creation, and **MCP (Model Context Protocol)** integration.

### 6. 🧩 Structured Output (`ch06_structured`)
* **Focus:** Extracting reliable, deterministic data formats from LLMs.
* **Key Concepts:** Using `PromptTemplate`, `ChatPromptTemplate`, `MessagesPlaceholder`, and enforcing structured outputs with **Pydantic** models and JSON schemas.

### 7. 🧠 Memory (`ch07_memory`)
* **Focus:** Persisting conversation history and managing multi-session states.
* **Key Concepts:** Checkpointers, `InMemorySaver` for local development, **PostgreSQL (`langgraph-checkpoint-postgres`)** for production persistence, and switching across conversation threads.

### 8. 🛡️ Middleware (`ch08_middleware`)
* **Focus:** Intercepting, controlling, and optimizing agent behavior at runtime.
* **Key Concepts:** Middleware architecture and implementing *Summarization Middleware* to automatically condense long-running conversations.

### 9. 🕸️ LangGraph (`ch09_langgraph`)
* **Focus:** Stateful, cyclic, and conditional graph-based agent workflows.
* **Key Concepts:** `StateGraph`, conditional edges, and building an autonomous **Write** $\rightarrow$ **Review** $\rightarrow$ **Revise** loop for iterative article generation.

### 10. 👥 Multi-Agent Systems (`ch10_multi_agent`)
* **Focus:** Designing collaborative systems with multiple specialized AI agents.
* **Key Concepts:** Implementing the **Supervisor Pattern** to analyze incoming tasks and dynamically route them to specialized sub-agents.

## 📂 Repository Structure

```text
├── ch01_chatbot/        # Streaming chatbot, token & context management
├── ch02_classifier/     # Sentiment analysis & Hugging Face NLI
├── ch03_embeddings/     # Sentence Transformers & semantic search
├── ch04_rag/            # PDF RAG pipeline & ChromaDB
├── ch05_agent/          # LangChain agents, Tavily & MCP
├── ch06_structured/     # Prompt templates & Pydantic outputs
├── ch07_memory/         # InMemorySaver & PostgreSQL checkpointers
├── ch08_middleware/     # Summarization middleware
├── ch09_langgraph/      # Stateful workflows & cyclic agents
├── ch10_multi_agent/    # Supervisor pattern multi-agent system
├── .env.example         # Environment variables template
├── Pipfile              # Pipenv dependencies & Python 3.14 config
├── Pipfile.lock         # Locked dependency versions
└── README.md
```

## ⚙️ Setup & Installation

This project uses **Pipenv** for dependency management.

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
   cd YOUR_REPO_NAME
   ```

2. **Install Pipenv (if not already installed):**
   ```bash
   pip install pipenv
   ```

3. **Install dependencies and activate the virtual environment:**
   ```bash
   pipenv install
   pipenv shell
   ```

4. **Configure environment variables:**
   Create a `.env` file in the root directory (or copy `.env.example`) and add your credentials:

   * **`GROQ_API_KEY`**: Get your API key from [Groq Console](https://console.groq.com/keys)
   * **`HF_TOKEN`**: Generate an access token at [Hugging Face Settings](https://huggingface.co/settings/tokens)
   * **`TAVILY_API_KEY`**: Get your search API key from [Tavily](https://app.tavily.com/)
   * **`DATABASE_URL`**: Connection string for your local or hosted [PostgreSQL](https://www.postgresql.org/) database

   ```env
   GROQ_API_KEY="your_groq_api_key"
   HF_TOKEN="your_huggingface_token"
   TAVILY_API_KEY="your_tavily_api_key"
   DATABASE_URL="postgresql://user:password@localhost:5432/dbname"
   ```

5. **Run an example:**
   Navigate into any chapter directory and run the corresponding script:
   ```bash
   cd ch01_chatbot
   python main.py
   ```

## 🙏 Acknowledgements

* **Course Video:** [NeonLearn - AI Engineering Full Course (YouTube)](https://www.youtube.com/watch?v=WIW5hN-hApQ)
