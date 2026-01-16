# Spring AI Advanced Chat Memory

A proof-of-concept for handling long-term conversational memory in Spring AI.

Most Spring AI tutorials only cover short-term memory (in-memory/session-based). This project implements a dual-layer system that combines standard `ChatMemory` with a `VectorStore` (PGVector) to persist context across different sessions and conversations specific to a user.

## Core Concepts

The logic is implemented via custom Spring AI Advisors found in `domain/advisor`.

### 1. Hybrid Advisor (`HybridChatMemoryAdvisor`)
**"The Standard RAG Approach"**

This advisor retrieves relevant history based on the user's current query and appends it to the system prompt. It treats all memory equally.

*   **Read:** Fetches documents from the Vector Store similar to the user's prompt + current session history.
*   **Write:** Every single message (User and AI) is embedded and saved to the Vector Store.
*   **Pros:** You never lose data; simple to implement.
*   **Cons:** The Vector Store fills up with conversational noise ("Hello", "Thank you"), degrading retrieval quality over time.

### 2. Fact Extraction Advisor (`FactExtractionChatMemoryAdvisor`)
**"The Smart Approach"**

Instead of dumping every interaction into the database, this advisor filters information before saving it.

*   **Strategy:** Keeps the full conversation in short-term memory for the current session.
*   **Distillation:** After the AI responds, a secondary background LLM call analyzes the interaction.
*   **Persist:** It only saves to the Vector Store if it detects a permanent fact (e.g., "User is allergic to peanuts" or "User prefers Java").
*   **Result:** The long-term memory remains clean, dense, and highly relevant.

---

## Tech Stack

*   **Language:** Java 25
*   **Framework:** Spring Boot 3.5.9, Spring AI 1.1.2
*   **LLM (Chat):** Groq (via OpenAI starter)
*   **LLM (Embeddings):** Ollama (Local)
*   **Vector Store:** PostgreSQL (PGVector)

---

## Setup Guide

### 1. Database (PGVector)
This project uses a Docker container for PostgreSQL with the `pgvector` extension.

Run the compose file:
```bash
docker compose up -d
```

*Port: 5433 (mapped from 5432)*

### 2. Embedding Model (Ollama)
We use a local embedding model to save costs and reduce latency.

1.  [Download and Install Ollama](https://ollama.com/download).
2.  Pull the embedding model specified in `application.yaml`:
    ```bash
    ollama pull nomic-embed-text
    ```
3.  Ensure Ollama is running on port `11434`.

### 3. Chat Model (Groq)
We use Groq for high-speed inference. Since Spring AI supports Groq via the OpenAI compatibility layer:

1.  Get an API Key from [Groq Cloud Console](https://console.groq.com/keys).
2.  Export it as an environment variable (or set it in your IDE run config):
    ```bash
    export OPENAI_API_KEY=gsk_your_groq_api_key_here
    ```
    *Note: The application is configured to route OpenAI client calls to `https://api.groq.com/openai`.*

### 4. Run the Application
```bash
./gradlew bootRun
```

---

## Usage

The API requires `user-id` and `conversation-id` headers to scope the memory.
You can use SecurityContext to get userId.

### Endpoint

`POST /api/chat`

### Example: Teaching the AI a fact

```bash
curl -X GET "http://localhost:8080/api/chat" \
     -H "Content-Type: text/plain" \
     -H "user-id: 101" \
     -H "conversation-id: session-1" \
     -d "My favorite programming language is Java version 25."
```

*Result:* The `FactExtractionChatMemoryAdvisor` will detect this is a fact and save "User's favorite programming language is Java version 25" to the vector store.

### Example: New Session, Same User

Change the `conversation-id` but keep the `user-id`. The AI should remember the fact.

```bash
curl -X GET "http://localhost:8080/api/chat" \
     -H "Content-Type: text/plain" \
     -H "user-id: 101" \
     -H "conversation-id: session-2" \
     -d "What language should I use for my next project?"
```

---

## Configuration

Adjust settings in `src/main/resources/application.yaml`.

* **`spring.ai.vectorstore.pgvector.dimensions`**: Set to `768` (matches `nomic-embed-text`). If you change the embedding model, update this value.
* **`spring.ai.openai.chat.options.model`**: Defaults to `openai/gpt-oss-120b` (Groq model).