# Lesson: an LLM design review

Senior LLM interviews and real design reviews follow the same path. Each step uses one of the deep dives, and a good
answer puts a number on every step.

1. **Requirements.** Task, users, languages, latency (TTFT, TPOT), cost per request, privacy (can data leave the
   building?), and the quality bar, stated as a metric on a test set you will build.
2. **Adaptation strategy**, cheapest first: prompting with examples; retrieval for knowledge that changes or must be
   cited; fine-tuning (LoRA, then full) for format, style, domain language and skills; preference optimization or RL for
   behaviour that is easier to judge than to demonstrate; pretraining or continued pretraining only for a new language
   or domain at scale.
3. **Model size.** The smallest model that meets the bar after adaptation, because inference cost scales with
   parameters on every token forever. Distill from a larger one if needed.
4. **Training budget.** Tokens × `6N` FLOPs, at a realistic MFU, on the GPUs you have: days and GPU-hours.
5. **Evaluation.** A held-out, decontaminated test set for the task; automated metrics where they exist (exact match,
   pass@k, retrieval recall); a calibrated LLM judge plus human review elsewhere; regression checks on general skills
   and safety.
6. **Serving.** Precision (BF16, FP8, INT4), parallelism, and the number of GPUs for prefill and decode at the peak
   traffic, with the KV-cache capacity check.
7. **Operations.** Monitoring of quality and drift, feedback collection, a path to retrain, and rollback.

The two exercises below are steps 4 and 6 as code; the design essay is the whole list; the projects are the hands-on
version.
