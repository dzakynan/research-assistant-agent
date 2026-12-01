# Retrieval Augmented Generation (RAG) Basics

Retrieval augmented generation, or RAG, gives a language model extra documents at question time. First the system retrieves the most relevant passages from a document collection. Then the model writes an answer using those passages, and can cite them as sources.

Documents are usually split into small chunks. Retrieval can use keyword matching, such as BM25, or embeddings, which turn text into vectors so that similar meanings are close together. Many systems combine both. The retrieved chunks are placed in the prompt together with the question.

RAG reduces hallucination because the answer is grounded in real text, and it lets a system use private or recent information without retraining the model. The quality of the answer depends heavily on retrieval quality, so chunk size, ranking and the number of retrieved passages must be tested.
