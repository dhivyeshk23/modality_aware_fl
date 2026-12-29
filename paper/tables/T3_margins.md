**Table 3. Pairwise margins in held-out TB AUC.**

| Fold       | Config | Seed      | modality-aware - FedAvg | modality-aware - centralised | FedAvg - centralised |
|------------|--------|-----------|-------------------------|------------------------------|----------------------|
| Shenzhen   | 15x2   | seed 42   | 0.0229                  | -0.064                       | -0.0869              |
| Shenzhen   | 15x2   | seed 1337 | -0.0443                 | 0.023                        | 0.0674               |
| Shenzhen   | 30x1   | seed 42   | 0.0483                  | -0.0051                      | -0.0534              |
| Montgomery | 15x2   | seed 42   | -0.014                  | 0.0088                       | 0.0228               |
| Montgomery | 30x1   | seed 42   | -0.0069                 | 0.0095                       | 0.0164               |
| mean ± sd  |        |           | +0.0012 ± 0.0356        | -0.0056 ± 0.0342             | -0.0067 ± 0.0623     |
| wins       |        |           | 2/5                     | 3/5                          | 3/5                  |

Every margin is computed within a fold, against that fold's own baseline, over the five post-genomic-fix configurations. The wider seven-run figure quoted in RESULTS.md R4 (mean +0.0072, sd 0.0312) additionally includes the two aug2_* runs: the genomic bug did not affect the TB head, which is structurally blocked from genomic features, so their TB AUC remains valid even though their resistance figures do not. Either set is defensible for the TB margin; say which you used.
