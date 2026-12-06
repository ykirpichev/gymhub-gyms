# Round to BF16 by hand

BF16 is the top 16 bits of a float32: the sign, all 8 exponent bits and the top 7 mantissa bits. Converting a float32 to BF16 means dropping the low 16 bits, rounding to the nearest representable value, with ties going to the value whose last kept bit is 0 (round half to even).

Write `solve(values)` that converts each value to float32, rounds it to BF16 with integer operations on its bits, and returns the BF16 values as a list of Python floats. Don't use PyTorch. All inputs are finite and small enough that rounding does not overflow.

```
solve([1.0, 257.0, 259.0, 0.1])  ->  [1.0, 256.0, 260.0, 0.10009765625]
```

#### What interviewers look for

- Viewing the float's bits as an integer: `np.asarray(values, np.float32).view(np.uint32)`.
- The rounding trick: add `0x7FFF` plus the lowest kept bit, then clear the low 16 bits.
- Saying why the trick works: adding `0x7FFF` carries into the kept bits exactly when the dropped part is more than half; the extra `+ lsb` decides the exact half.

#### Follow-ups

- What does the trick do to a value just below the largest float32? (Rounds up to infinity.) And to `NaN`? (It can turn a NaN into infinity; real converters check for NaN first.)
- Why does truncation (just dropping the bits) bias training, and where is it still used?
- How would you convert to FP16, which has a different exponent width?
