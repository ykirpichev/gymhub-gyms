#### Approach

A helper for the pooled two-proportion z-test keeps the three checks short. The order is the order of trust: an
experiment with a sample ratio mismatch is broken and none of its numbers mean anything; a guardrail breach blocks
the launch whatever the primary metric says; only then does the primary metric decide.

#### What the tests show

A 3% imbalance in assignment over 100,000 users is a chi-square of about 22, far past the threshold: something in
assignment or logging is broken (bots filtered in one arm, a crash before logging, a redirect). In the guardrail test
the conversion lift is real, yet errors rose by 28%, which a launch review would not accept. A 1% lift on a 10% base
with 50,000 users per arm is inside the noise; the sample size calculator from the evaluation track says how many
users it would take.

#### Beyond the readout

A real review adds CUPED or other variance reduction, the delta method for ratio metrics, a correction or a
pre-registered primary metric when many metrics are examined, segment checks (new users, platforms), and the effect
over time to rule out novelty.
