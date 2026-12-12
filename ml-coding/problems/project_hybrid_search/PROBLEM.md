# Project: a hybrid search engine with an evaluation

Build a small search engine over about 10,000 passages (a public dataset with relevance labels, such as a BEIR subset)
and find out which stages earn their latency cost.

#### First checkpoint

Start with 20 passages and two queries. Give one query an exact product code and phrase the other using synonyms. Record the top three IDs for BM25, dense retrieval and rank fusion.

#### What to bring to the review

Use a fixed held-out query set. Include one case where fusion hurts, or describe how you looked for one. Recommend a configuration given a latency budget.

Use the checklist to record the work you verified yourself. Keep the code, input seed and measurements together so a reviewer can reproduce your results.
