# Memory of a 4-bit 70B model

A **70-billion-parameter** model is quantised to **4-bit** weights with one **FP16** scale for every **group of 128**
weights. How many **GB** do the weights and scales take? Use 1 GB = ${10^9}$ bytes, and ignore the few layers often
left in higher precision.
