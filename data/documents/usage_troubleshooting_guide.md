# Usage and Troubleshooting Guide

## Basic setup

The project should be opened from the repository root folder. The Python virtual environment should be selected in VS Code. The main application package is split into `api`, `src`, `data`, `tests`, and `vectorstore`.

## Running the API

The API is run with Uvicorn by pointing it at `api.main:app`. The server exposes interactive documentation at `/docs`. The health endpoint is `/health`.

## Using the API docs

Open the API documentation page in the browser, expand an endpoint, click "Try it out", enter the JSON request body, and click "Execute". Use `/ingest` after adding files. Use `/query` to ask questions.

## Ingestion workflow

The ingestion workflow scans `data/documents`, loads supported files, splits documents into chunks, creates embedding vectors, and stores the chunks in the Chroma collection. If `reset` is true, the old collection is deleted before rebuilding.

## Checking vector store status

Use `/vectorstore/status` to confirm the number of chunks currently stored. If `total_chunks` is zero, the model has no document knowledge to retrieve. If the number is small, the model only has limited information.

## When answers are too generic

If answers are too generic, add more detailed documents. Include examples, exact policy values, names, procedures, command descriptions, definitions, and known limitations. Then run ingestion again with `reset: true`.

## When answers are incorrect

If an answer is incorrect, check the returned `sources` field. If the source chunks do not contain the correct answer, add or improve the source documents. If the source chunks contain the answer but the model still answers incorrectly, make the documents clearer and ask a more specific question.

## When the model says it does not know

The model should say it does not know when retrieved chunks do not contain enough information. This is a safer result than inventing an answer. To fix it, add documents that contain the missing information and ingest again.

## When the Groq key is missing

If `GROQ_API_KEY` is missing, the API can still load but `/query` cannot generate LLM answers. Add the key to `.env`, restart the server, and try again.

## When port 8000 is blocked

If port 8000 is blocked or already used, run the server on another port such as 8001. The API path remains the same, but the base URL changes.

## When Hugging Face downloads occur

The first embedding run may download the sentence-transformer model. After the model is cached locally, future ingestion and retrieval should load it from cache.

## When PDF text is missing

Some PDFs contain scanned images instead of selectable text. The basic loader can read normal text PDFs, but scanned PDFs may need OCR before ingestion.

## Improving retrieval quality

Retrieval quality improves when documents use headings, direct wording, and repeated key terms. For example, a refund policy document should include words such as refund, return, order number, trial limit, cancellation, billing, and subscription.

## Improving answer quality

Answer quality improves when the retrieved chunks contain all details required by the question. A good document should include who, what, when, where, why, and how details. If possible, include examples and edge cases.

## Useful questions to test the system

What is the purpose of the system?

Where should I put documents?

How does ingestion work?

What is an embedding?

What is ChromaDB used for?

Why does the system rewrite a query?

What should I do if the answer is wrong?

How do I check whether documents are ingested?

What file types are supported?

What is the refund policy?

