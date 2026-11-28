# Chapter 04 — Retrieval-Augmented Generation (RAG)

## Overview
Combines document loading, chunking, vector storage, and LLM generation so responses are grounded in external reference documents.

## What Was Built & Covered
- Loading and splitting documents into chunks.
- Storing embeddings in a vector database and querying relevant chunks.
- Generating grounded answers from retrieved context.

## Tools & Why They Were Used
- **Document loaders & text splitters (`pypdf`, `langchain-text-splitters`)**: Reads source files and splits long text into manageable chunks that fit within model context limits.
- **Chroma (`langchain-chroma`)**: Stores chunk embeddings locally as a vector database and retrieves the most relevant chunks for a user query.
- **LLM API / Groq (`GROQ_API_KEY`)**: Synthesizes the final answer using the retrieved context chunks.

