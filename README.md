# MRDRAG — Multi-Round Diagnostic Retrieval-Augmented Generation

> **Specialty:** A **Mixture-of-Experts style, multi-turn diagnostic RAG** prototype
> for cardiology Q&A that asks clarifying questions across several dialogue rounds
> instead of answering in a single retrieval pass.

## What this repository is

`Singleprototype.ipynb` (8 code cells) is a Colab research prototype exploring
how an embedding-based retriever can be organized into "expert" clusters, matched
to a patient query, and driven iteratively with clarifying questions.

## Specialties & algorithm

1. **Dataset schema:** CSV with columns `question`, `answer`,
   `clarifying_question`, `follow_up`, `disease_type`, `medication`, `precautions`
   (expected at `/content/cardiology-qa-training-data.csv` in Colab; not committed)
2. **Embeddings:** `sentence-transformers/all-MiniLM-L6-v2` encodes all questions
3. **Expert clustering:** `sklearn.cluster.KMeans` partitions the question bank
   into specialist "experts"; `cosine_similarity` scores both query→question
   similarity and cluster-level **expert confidence**
4. **`get_precise_moe_answer(query)`:** returns the best matched question, answer,
   similarity score, expert confidence, and a generated clarifying question
5. **Multi-round dialogue loop:** prints a concise first sentence of the doctor's
   answer plus a clarifying question, reads the patient's reply, appends
   `" Additional info: <reply>"` to the running query, and retrieves again
6. **Iterative refinements:** later cells add explicit `input("Patient: ")`
   loops, NLTK `sent_tokenize`, and follow-up/precaution handling. Several cells
   redefine the same functions — the **final cell holds the most complete version**

## Requirements

```bash
pip install sentence-transformers scikit-learn pandas nltk
```

Place `cardiology-qa-training-data.csv` at the path referenced in the notebook
(the dataset is external) and run in Colab or Jupyter.

## Related work

Conceptually related to `SentinelRAG` (medical-device surveillance GraphRAG) and
`VOICEAI` (voice-to-SOAP prototype) — all three are medical-domain AI experiments.

## Disclaimer

Research prototype only — not a medical device, not validated clinically, and not
a substitute for a qualified clinician. Do not use for diagnosis or treatment.

## License

MIT — see [LICENSE](LICENSE).
