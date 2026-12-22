# Fit through broken sensors

Calibrate a sensor from paired readings. A few of the pairs are corrupted.

Find the `w` and `b` that minimize `Σ huber(yᵢ − w·xᵢ − b)`, where `huber(r) = r²/2` if `|r| ≤ δ` and `δ(|r| − δ/2)` otherwise. Return `[w₁, …, w_d, b]`, each within 0.001 of the minimizer.

Iterate until the parameters stop changing; a fixed handful of steps isn't enough on every case. A residual can be exactly 0.
