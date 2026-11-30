# Lesson: what a senior design answer looks like

The worked designs earlier in the course show complete answers. This capstone asks you to produce them yourself, under
the same rubric a senior interviewer uses. Before you start, here is what moves an answer from "solid" to "senior".

##### Senior signals

| signal | what it sounds like |
|---|---|
| owns the objective | "Clicks would reward clickbait; I'd optimise 7-day retention, with clicks as a fast proxy I check against it." |
| sizes before drawing | "40k requests a second at peak, 500 candidates each: 20M scores a second, so the ranker gets about 1 ms of CPU per 50 items." |
| separates model from policy | "The model predicts; the threshold, the value weights and the caps are product decisions tuned in experiments." |
| names failure modes early | leakage, skew, feedback loops, cold start, position bias, delayed labels, drift |
| plans the launch | offline gates, shadow, canary, A/B with guardrails and variance reduction, a holdout |
| has a cost model | GPU or CPU hours per day, and the cheapest change that meets the goal |

##### A compressed example: ranking push notifications

*Prompt: "Decide which notifications to send to 200 million users a day."*

- **Objective.** Not open rate alone: every push risks an uninstall or a disabled permission. Predict, per candidate
  notification, `p(open)` and `p(disable or uninstall)`, and send if
  `value(open) · p(open) − cost · p(disable) > threshold`, with a per-user daily cap.
- **Size.** 200M users × ~20 candidates a day = 4 billion scores a day, about 46k a second on average, batched in
  windows; no tight latency, so it can run as micro-batches every few minutes.
- **Data.** Labels are opens within a window (delayed, so wait or model the delay), disables and uninstalls (rare,
  heavily weighted). Features: user's recent activity and notification history (fatigue), content, time of day, the
  sender's relationship to the user.
- **Model.** A multi-task GBDT or neural model with both heads; calibrated, because the decision compares expected
  value with a threshold.
- **Serving.** Candidate notifications flow from producers into a queue; a scorer applies the policy and the caps; a
  scheduler picks the send time per user.
- **Evaluation.** Offline log loss and calibration per head. Online: an A/B test on daily active users and retention,
  with guardrails on disable rate and complaint rate, plus a long-term holdout because notification fatigue builds over
  weeks.
- **Risks.** Feedback loops (users who receive fewer pushes look less engaged), fairness across senders, and a bug that
  sends too many: a hard global rate limit independent of the model.

```mermaid
flowchart LR
  P["producers: social, content, transactional"] --> Q["candidate queue"]
  Q --> S["scorer: p(open), p(disable)"]
  S --> D["policy: value minus cost, caps"]
  D --> T["send-time scheduler"]
  T --> U["user devices"]
  U --> L["opens, disables, uninstalls"]
  L --> S
```

##### How to use this capstone

The three coding exercises build the parts you would sketch for a recommender (the pipeline, its capacity, its launch
readout). The essays are full designs: write 400 to 900 words, as you would talk for 35 minutes. Each rubric line is a
thing a senior interviewer writes down; an answer that covers the lines with numbers passes.
