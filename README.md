# NLP Sentence Search

This is a simple Python project to find the most similar sentence from a list of sentences given a user query. It uses **Sentence Transformers** for embeddings and **cosine similarity** for similarity calculation.

---

## Features

- Preprocesses text by converting to lowercase, removing stopwords, and lemmatizing.
- Encodes sentences and queries using `all-MiniLM-L6-v2` model from Sentence Transformers.
- Finds the most similar sentence to a query using cosine similarity.
- Easy to extend with more sentences or integrate into larger NLP projects.


Example
User query: What is NLP?
Best match: NLP is a part of artificial intelligence
