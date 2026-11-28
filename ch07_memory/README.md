# Chapter 07 — Persistent Memory with Checkpointers

## Overview
Persists conversation state in PostgreSQL (`DATABASE_URL`) rather than keeping it only in memory, enabling multi-turn threads across restarts.

## What Was Built & Covered
- Configuring a PostgreSQL checkpointer for state persistence.
- Resuming and isolating conversations using thread IDs.

## Tools & Why They Were Used
- **PostgreSQL & `langgraph-checkpoint-postgres` (`DATABASE_URL`)**: Persists graph/conversation checkpoints durably in a database so threads survive process restarts.

