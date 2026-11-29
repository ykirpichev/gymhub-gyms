# Lesson: systems around the model, and how to measure them

Most LLM products are a model plus retrieval, tools and a loop. Most of their failures are in those parts, and most
claimed improvements disappear under careful evaluation. This track covers both halves.

##### A RAG pipeline, stage by stage

```mermaid
flowchart LR
  D["documents"] --> C["parse and chunk"] --> E["embed and index (plus BM25)"]
  Q["question"] --> RW["rewrite or expand the query"] --> R["hybrid retrieve: top 50"]
  E --> R
  R --> RR["rerank: top 5 to 10"] --> A["assemble context with sources"] --> G["generate with citations"]
```

- **Chunking.** Too small and a chunk loses its context ("it increased by 4%": what did?); too large and it dilutes the
  embedding and wastes the context window. 200 to 800 tokens with some overlap is a common start; split on structure
  (headings, paragraphs) rather than at arbitrary token counts, and prepend the document title or a short
  generated context to each chunk.
- **Retrieval.** Hybrid (BM25 plus dense, fused) beats either alone on most corpora; a cross-encoder reranker on the top
  50 is usually the single largest quality gain.
- **Context assembly.** Models use the beginning and the end of a long context better than the middle (**lost in the
  middle**), so put the best evidence first, deduplicate, and keep the context short.
- **Generation.** Ask for citations to chunk ids, and for an explicit "not in the sources" answer when retrieval
  failed.

Measure the stages separately: retrieval with recall@k and nDCG on labelled questions, generation with faithfulness
(is every claim supported by the context?) and answer relevance.

##### Long context or retrieval?

Million-token contexts make "put everything in the prompt" possible, but cost grows with every token on every request,
latency grows with the prefill, and quality still degrades over long, distractor-rich inputs. Retrieval wins for large,
changing corpora and for cost; long context wins for reasoning across a whole document or codebase, often combined
with prefix caching of the stable part.

##### The agent loop

An agent is a model called in a loop: observe, decide (a tool call or a final answer), act, and append the result to
the context. ReAct interleaves reasoning and actions; planners write a plan first and execute steps. The engineering is
in the loop's boundaries:

- tools with precise schemas and validated arguments, idempotent where possible;
- a step and cost budget, timeouts and retries with backoff;
- memory beyond the context window (summaries, a scratchpad, retrieval over past steps);
- human confirmation for irreversible actions, and sandboxing for code execution.

Errors compound: with a 95% success rate per step, a 20-step task succeeds about a third of the time. Shorter plans,
verification steps and recovery from tool errors matter more than a cleverer prompt.

##### Measuring models

- **pass@k** for code and math: the chance that at least one of `k` samples is correct. Estimate it from `n ≥ k`
  samples with `c` correct, without bias, as ${1 - \binom{n-c}{k} / \binom{n}{k}}$, not as ${1 - (1 - c/n)^k}$.
- **LLM-as-judge** scales evaluation but has biases: position (prefers the first or the second answer), verbosity
  (prefers longer), self-preference (prefers its own model family), and sensitivity to formatting. Swap the order and
  average, control for length, calibrate the judge against human labels on a sample.
- **Arena ratings** (Elo or Bradley-Terry over pairwise human votes) rank models by preference: with ratings $R_A$ and
  $R_B$, A's expected score is ${1 / (1 + 10^{(R_B - R_A)/400})}$ and an update moves `R_A` by `K · (result − expected)`.
- **Contamination:** benchmark questions in the pretraining data inflate scores. Check n-gram overlap with the training
  corpus, compare performance on rephrased or newly written questions, and prefer benchmarks with private or fresh
  test sets.
- **Agents** are evaluated on outcomes in realistic environments (SWE-bench for code, tool-use and browsing benchmarks),
  with repeated runs because a single run is noisy, and with the cost per task reported next to the success rate.

##### Where to go next
- *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (Lewis et al.); *Lost in the Middle* (Liu et al.);
  *ReAct* (Yao et al.); *Evaluating Large Language Models Trained on Code* (Chen et al.) for pass@k; *Judging
  LLM-as-a-Judge with MT-Bench and Chatbot Arena* (Zheng et al.).
- The ML coding gym's retrieval and agent tracks implement these pieces.
