# Self-Healing RAG System Knowledge Base

## Main purpose

The Self-Healing RAG System is a document-based question answering service. Its purpose is to answer user questions from the information stored in the local document collection. It reduces hallucinations by retrieving relevant document chunks, generating an answer from those chunks, grading whether the answer is grounded, and retrying with a rewritten query if the first answer is not supported.

## What the system can do

The system can answer questions about documents that have been placed in the `data/documents` folder and ingested into the Chroma vector store. It can retrieve relevant chunks from text, Markdown, and PDF files. It can generate answers with Groq Llama, verify whether the answer is grounded in retrieved context, and return source snippets in the API response.

## What the system cannot do

The system cannot reliably answer questions about information that is not present in the ingested documents. It does not automatically know private company data, personal data, live news, account details, or facts that were never added to the document store. If the retrieved documents do not contain enough evidence, the correct behavior is to say that there is not enough information.

## Core architecture

The offline phase loads documents, splits them into chunks, embeds each chunk into a numeric vector, and stores the chunk plus vector in ChromaDB. The online phase receives a question, embeds the question, searches ChromaDB for similar vectors, sends the retrieved chunks to the Groq model, grades the generated answer, and either returns the answer or retries with a rewritten query.

## Technologies used

The project uses FastAPI for the HTTP API, LangGraph for the corrective RAG workflow, ChromaDB for vector search, sentence-transformers for local embeddings, Groq for Llama model inference, Pydantic for request and response validation, python-dotenv for environment variables, and pytest for tests.

## Important API endpoints

`GET /health` checks whether the API server is running.

`POST /query` asks a question. The request body should include a `question` field. The response includes the answer, status, final query, retry count, grading reason, and source chunks.

`GET /vectorstore/status` shows the current Chroma collection name, number of stored chunks, persistence path, and source document directory.

`POST /ingest` rebuilds or updates the vector store from files in `data/documents`. Use `reset: true` when you want to clear the old collection and rebuild from the current documents.

## How to add more knowledge

To add more knowledge, place `.txt`, `.md`, or `.pdf` files inside `data/documents`. Then run ingestion with `reset: true`. After ingestion, use `/vectorstore/status` to confirm that the number of chunks increased. Then use `/query` to ask questions about the new documents.

## Why answers may be wrong

Answers may be wrong when the document store is empty, the documents do not contain the answer, the question is too broad, the retrieved chunks are only weakly related, or the LLM grading step accepts an answer that is not fully supported. Better documents, clearer questions, and more complete source material improve accuracy.

## Best question style

Good questions are specific. For example, "What is the refund window?" is better than "Tell me policy." "How do I ingest documents?" is better than "How does this work?" Specific questions help the vector search find the best chunks.

## Expected answer behavior

A good answer should use only retrieved context. It should be concise, mention the relevant facts, and avoid adding unsupported details. If the context is incomplete, the answer should say that there is not enough information.

## Common user questions

Question: What is this project?
Answer: It is a self-healing RAG system that answers questions from ingested documents and retries when an answer is not grounded.

Question: Where should documents go?
Answer: Documents should go in the `data/documents` folder.

Question: What file types are supported?
Answer: The ingestion pipeline supports `.txt`, `.md`, and `.pdf` files.

Question: Where are vectors stored?
Answer: Vectors are stored in a persistent ChromaDB database under `vectorstore/chroma_db`.

Question: Why do I need a Groq API key?
Answer: The Groq API key allows the application to call the Groq Llama model for answer generation, grading, and query rewriting.

Question: Does ChromaDB store text or only vectors?
Answer: The project stores both chunk text and chunk embeddings in ChromaDB, along with metadata such as source file, chunk id, and chunk index.

