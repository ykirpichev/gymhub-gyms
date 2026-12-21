# Critique a flawed design

Review the following ad click-through prediction system. Identify each design flaw, explain its impact and propose a correction.

> We trained a deep model on 90 days of impressions with a **random 80/20 split**, and it reaches **98.9% accuracy**
> on the test set (the click rate is 1.1%). Features include the user's click count **for the day of the impression**,
> computed in a nightly Spark job; at serving the same feature comes from a new streaming job written by another team.
> Training uses impressions in the **positions where ads were shown**, with no other change. The model is retrained
> **once a quarter**. Because the offline numbers are so good, we plan to switch **all traffic** to it next Monday.
