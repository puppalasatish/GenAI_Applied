# 05 - Retrieval-augmented generation from scratch

**Problem.** Answer questions about a small product knowledge base (the fictional "Nimbus Notes"
help centre in `datasets/helpdesk_kb/`) with answers that cite their sources, and say
"I don't know" when the documents do not cover the question.

**Technique.** Every moving part is written by hand so it can be inspected and measured:

| Stage | Options here | Where |
|---|---|---|
| Chunking | fixed-size window with overlap, sentence packing, markdown-heading sections | `rag/chunking.py` |
| Dense retrieval | feature-hashing embedder (unigrams + bigrams) or TF-IDF, cosine search in a tiny vector store | `genai_kit/retrieval.py` |
| Sparse retrieval | Okapi BM25 | `rag/bm25.py` |
| Hybrid | reciprocal rank fusion of dense + BM25, then an IDF-coverage rerank of the short list | `rag/pipeline.py` |
| Query rewriting | explicit synonym map ("yearly" -> "annual") | `rag/pipeline.py` |
| Generation | numbered sources in the prompt, citations like `[2]` checked against the source count | `genai_kit/grounding.py` |
| Evaluation | hit@1, hit@k, MRR (document level) and evidence@1/@k (the answer text is really in the chunk) | `rag/evaluate.py` |

## Run

```bash
python projects/05_rag/demo.py
python projects/05_rag/demo.py "Is my data stored in Europe?"
pytest projects/05_rag
```

Offline results (deterministic):

```
Retrieval quality on 10 paraphrased questions:

config               chunks  hit@1  hit@3   MRR  evid@1  evid@3
fixed/dense              25   0.60   0.80  0.70    0.40    0.80
fixed/bm25               25   0.80   0.80  0.80    0.50    0.80
sentence/bm25            20   0.50   0.70  0.60    0.30    0.70
heading/hybrid           26   0.70   0.80  0.75    0.40    0.80
heading/hyb+rerank       26   0.70   0.80  0.75    0.60    0.70
  + query rewrite        26   0.90   1.00  0.95    0.80    0.90
```

(abridged; the demo prints every combination, plus the same table for the 14 shared golden
questions, where everything scores close to 1.0.)

## What the numbers taught me

- **The easy golden set hides differences.** The shared questions reuse the documents' own
  wording, so every configuration looks perfect. A second set of *paraphrased* questions
  ("money back" instead of "refund", "card is declined" instead of "payment fails") is what
  separates the approaches. Hand-written evaluation data needs this kind of adversarial wording.
- **Document hit-rate is not enough.** `hit@3` can be 0.8 while `evidence@1` is 0.4: the right
  document was found but the top chunk did not contain the answer. Measuring whether the answer
  is actually inside the context is closer to what the generator needs.
- **Chunk boundaries matter.** Heading-based chunks beat sentence packing here because the help
  articles are already organised by topic; sentence packing splits related facts apart.
- **Reranking is a trade-off.** The coverage reranker lifted evidence@1 but dropped one hit from
  evidence@3 on this small set. A cross-encoder would do better; the hook is in place.
- **Query rewriting helped most.** Be careful with this result: I wrote the synonym map while
  looking at the paraphrased set, so it is optimistic. With a real model, the same hook can ask
  the LLM to rewrite the query (or use HyDE) without hand-curated lists.

## Honest limits

- The offline "generator" (`extractive_answer_handler`) copies the best-overlapping sentences and
  cites them. It shows the prompt format and citation checks working, but it is not a language
  model: on paraphrased questions it often picks the wrong sentence even when retrieval is right.
  Set `GENAI_PROVIDER=openai` (or `azure`/`ollama`) to use a real model with the same pipeline.
- The hashing embedder has no notion of meaning; real embeddings would close much of the gap
  between dense and BM25 on paraphrases.
