# LangGraph Overview

LangGraph is a Python library for building stateful AI agents as graphs. Each step of the agent is a node, and edges decide which node runs next.

The core ideas are state, nodes, edges and conditional edges. State is a shared object that every node can read and update. A node is a function that receives the state and returns changes to it. A conditional edge is a routing function that looks at the state and chooses the next node, which allows loops and branching.

LangGraph handles persistence with checkpointers. A checkpointer saves the state after every step under a thread id. When the same thread id is used again, the agent continues with its saved state, so it can remember earlier turns even after the program restarts. Common checkpointers are in-memory, SQLite and Postgres.

LangGraph also supports human-in-the-loop interrupts, which pause a graph so a person can approve or edit a step, and streaming, which lets an application show progress node by node.

# Choosing LangGraph versus a simple chain

A simple chain runs a fixed sequence of steps. A graph is better when the agent must make decisions, retry a step, or loop until a condition is met. The price of a graph is more design work, because the developer must define the state and the routing rules clearly.
