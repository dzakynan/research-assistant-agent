# AI Agent Basics

An AI agent is a program that uses a language model to decide what to do next, calls tools to get information or take actions, and repeats until the task is done. A tool is a normal function with a name, a description and typed inputs, so the model can choose it and fill in the arguments.

A common design is planner, executor and responder. The planner breaks the request into steps, the executor calls tools, and the responder writes the final answer from the results. An optional evaluator checks whether the results are good enough and sends the agent back for another attempt if they are not.

Typical failure modes are hallucination, tool errors and endless loops. Good agents reduce these risks by grounding answers in tool results, citing sources, catching tool exceptions, and setting a maximum number of iterations.

Agent memory has two kinds. Short-term memory is the current conversation. Long-term memory is saved information that survives between sessions, such as past findings or user preferences.
