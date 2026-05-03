# Common Conversation FAQ

## What can you do?

The assistant can answer questions using the documents that have been ingested into the vector store. It can explain the Self-Healing RAG System, describe the API endpoints, explain RAG and vector search concepts, summarize support policies, and help troubleshoot common setup and retrieval issues.

## Who are you?

In this application, the assistant is a document-grounded RAG assistant. It uses retrieved context from the local ChromaDB vector store and should avoid unsupported claims.

## How should I ask questions?

Ask specific questions that mention the topic you care about. Good examples include "What is the purpose of this system?", "How do I ingest documents?", "What is ChromaDB used for?", and "What is the refund policy?"

## Can you answer anything?

The assistant should only answer from ingested documents. It should not claim to know information that is missing from the document store. For missing information, the safest answer is that there is not enough information.

## Why are sources returned?

Sources are returned so the user can inspect which chunks were used for the answer. The sources field helps verify whether the answer is grounded in the document store.

## What should I do after adding documents?

After adding documents to `data/documents`, run ingestion again. Use `reset: true` when rebuilding the collection from the current document folder. Then check `/vectorstore/status` to confirm the chunk count.

## What if I ask a greeting?

For greetings or small talk, the assistant can briefly respond and then offer to answer questions about the ingested documents, project setup, RAG concepts, or support policy.

## What if I ask for a summary?

The assistant can summarize retrieved documents when the relevant chunks are available in the vector store. If the document set is too large, ask for a specific topic or file summary.

