# GRU decoder results

A single-layer GRU used six rounds of noisy parity checks to decide
whether to flip the final majority vote in a simulated three-bit repetition code.

| Decoder | Error rate on 10,000 held-out runs |
| --- | ---: |
| Majority vote alone | 18.54% |
| Majority vote with GRU | 10.60% |

The GRU reduced the error rate by 7.94 percentage points on this test set.
