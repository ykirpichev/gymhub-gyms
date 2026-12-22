## Hint 1

Convolution output: `floor((size + 2·padding − kernel) / stride) + 1`. Each output channel has one kernel over all input channels, plus a bias.

## Hint 2

Averaging `B` trees with variance `σ²` and correlation `ρ` leaves `ρσ² + (1 − ρ)σ²/B`.
