# Chapter 09 — Self-Improving Workflow with LangGraph

## Overview
Implements a generator-reviewer loop in LangGraph where one step produces output, another scores it, and conditional edges loop back for revisions until the score meets the target threshold.

## What Was Built & Covered
- Stateful graph nodes and conditional routing in LangGraph.
- Iterative draft-and-score refinement loop.

## Tools & Why They Were Used
- **LangGraph (stateful graph & conditional edges)**: Models explicit state transitions and loops so drafts are revised until a reviewer score threshold is reached.

