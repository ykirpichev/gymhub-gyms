# Critique a flawed design

A colleague proposes this design for click-through prediction on a news site's ads. Write a design review: list the
problems you see, explain why each matters, and propose a fix for each.

> We trained a deep model on 90 days of impressions with a **random 80/20 split**, and it reaches **98.9% accuracy**
> on the test set (the click rate is 1.1%). Features include the user's click count **for the day of the impression**,
> computed in a nightly Spark job; at serving the same feature comes from a new streaming job written by another team.
> Training uses impressions in the **positions where ads were shown**, with no other change. The model is retrained
> **once a quarter**. Because the offline numbers are so good, we plan to switch **all traffic** to it next Monday.
