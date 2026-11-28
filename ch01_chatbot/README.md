# Chapter 01 — Chatbot with Memory, Streaming & Summarization

## Overview
Builds a conversational chatbot using Python and an LLM API (`GROQ_API_KEY`), adding conversation memory, real-time token-by-token streaming, and automatic conversation summarization every 10 messages to manage context and reduce token costs.

## What Was Built & Covered
- Interactive chat loop (`q` to quit, input normalization).
- System instructions and `temperature` tuning for deterministic vs. creative responses.
- Token-by-token streaming output for responsive UX.
- Conversation history tracking and periodic summarization every 10 messages.

## Tools & Why They Were Used
- **LLM API / Groq (`GROQ_API_KEY`)**: Generates chat responses, streams output incrementally, and summarizes older messages periodically so context stays bounded.
