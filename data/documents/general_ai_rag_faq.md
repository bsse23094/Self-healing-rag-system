# General AI, RAG, and Vector Search FAQ

## Artificial intelligence

Artificial intelligence is software that performs tasks that usually require human-like reasoning, language understanding, perception, prediction, or decision-making. In this project, AI is used to understand user questions, generate answers, grade answers, and rewrite queries.

## Large language model

A large language model, or LLM, is a model trained on large amounts of text to predict and generate language. LLMs can summarize, explain, classify, translate, and answer questions. LLMs may hallucinate if they answer without reliable context, so this project uses retrieved documents to ground the answer.

## Retrieval augmented generation

Retrieval augmented generation, or RAG, is a pattern where an application searches a knowledge base for relevant context before asking an LLM to answer. RAG improves accuracy because the model receives source material at answer time instead of relying only on its internal training.

## Corrective RAG

Corrective RAG is a RAG pattern that checks the quality of retrieved context or generated answers and then corrects the process when needed. This project uses corrective behavior by grading whether the answer is grounded, rewriting the query if the answer fails, and retrying retrieval.

## Self-healing behavior

Self-healing means the system attempts to recover from a weak answer automatically. If the grader decides that the generated answer is not supported by the documents, the system rewrites the question, retrieves again, and tries a new answer. After the retry limit is reached, it gives up instead of pretending to know.

## Embeddings

An embedding is a list of numbers that represents the meaning of text. Similar text should have similar embedding vectors. The project embeds every document chunk and every user question so ChromaDB can compare them by semantic similarity.

## Vector database

A vector database stores vectors and can quickly find vectors that are similar to a query vector. ChromaDB is the vector database used in this project. It stores chunk text, metadata, and embedding vectors.

## Chunking

Chunking splits large documents into smaller pieces. Smaller chunks are easier to retrieve accurately and fit into an LLM prompt. This project uses recursive character splitting with a configurable chunk size and overlap.

## Chunk overlap

Chunk overlap repeats a small amount of text between adjacent chunks. Overlap helps preserve context when important information sits near a chunk boundary.

## Grounding

Grounding means an answer is supported by source documents. A grounded answer should not include facts that are missing from the retrieved context.

## Hallucination

A hallucination is an answer that sounds plausible but is not supported by the available facts. RAG reduces hallucinations by giving the model source context, and grading reduces them further by checking whether the answer follows the source material.

## API

An API is an interface that allows software systems to communicate. This project exposes a REST API through FastAPI. Users can call `/query` to ask questions and `/ingest` to rebuild the vector store.

## Environment variable

An environment variable is a setting stored outside the code. This project uses environment variables for values such as `GROQ_API_KEY`, model name, collection name, retrieval count, chunk size, and retry limit.

## Virtual environment

A Python virtual environment is an isolated folder that stores project-specific Python packages. It prevents dependency conflicts between projects.

## FastAPI

FastAPI is a Python web framework for building APIs. This project uses FastAPI to serve `/health`, `/query`, `/ingest`, and `/vectorstore/status`.

## LangGraph

LangGraph is used to build stateful workflows. In this project it connects retrieve, generate, grade, rewrite, and give-up nodes into a loop.

## Groq

Groq provides fast inference for LLMs. This project uses Groq Llama for generation, answer grading, and query rewriting.

## Sentence transformers

Sentence transformers are models that create embeddings for sentences and paragraphs. This project uses the MiniLM sentence-transformer model for local embeddings.

## Good RAG documents

Good RAG documents are clear, specific, well-structured, and complete. They include definitions, policies, procedures, examples, frequently asked questions, and troubleshooting notes. They avoid vague references such as "it" or "this" without context.

