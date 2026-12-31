# MRDRAG — Multi-Round Diagnostic RAG

An experimental **Multi-Round Diagnostic Retrieval-Augmented Generation** prototype
for cardiology-style patient Q&A. Instead of a single retrieval pass, it clusters
questions into "experts" and asks clarifying questions across multiple rounds.

## How it works (`Singleprototype.ipynb`)

1. Load a Q&A CSV (`question`, `answer`, `clarifying_question`, `follow_up`,
   `disease_type`, `medication`, `precautions`) — expected at
   `/content/cardiology-qa-training-data.csv` in Colab.
2. Encode questions with `sentence-transformers/all-MiniLM-L6-v2`.
3. Partition questions into expert clusters with K-Means and compute cluster
   confidence (Mixture-of-Experts style routing).
4. Match an incoming patient query to the best expert/question via cosine similarity.
5. Return an answer **plus a clarifying question**, append the patient's reply to
   the query, and repeat in a doctor/patient dialogue loop.
6. Later cells add NLTK sentence tokenization and follow-up handling.

The notebook is a sequence of iterative experiments (several cells redefine the
same functions); start from the final cell for the most complete version.

## Requirements

```bash
pip install sentence-transformers scikit-learn pandas nltk
```

Place `cardiology-qa-training-data.csv` in the path expected by the notebook
(the dataset itself is not committed). Run in Jupyter or Google Colab.

## Medical disclaimer

Research prototype only — not a medical device and not a substitute for a
qualified clinician. Do not use for diagnosis or treatment decisions.

## License

MIT — see [LICENSE](LICENSE).
