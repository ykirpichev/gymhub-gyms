# When to disaggregate prefill and decode

A team serves a 70B chat model and misses its time-per-output-token target whenever long prompts arrive. Someone
proposes moving prefill and decode onto separate GPU pools. In a short answer, explain why the two phases interfere,
what disaggregation changes, what it costs, and one cheaper alternative to try first.
