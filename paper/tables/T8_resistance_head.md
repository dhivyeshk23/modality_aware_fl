**Table 8. Drug-resistance head, best validation AUC.**

| Fold       | Config | Seed      | Centralised | Federated, modality-aware | Federated, FedAvg |
|------------|--------|-----------|-------------|---------------------------|-------------------|
| Shenzhen   | 15x2   | seed 42   | 0.9993      | 0.9975                    | 0.9975            |
| Shenzhen   | 15x2   | seed 1337 | 0.9998      | 0.9985                    | 0.9982            |
| Shenzhen   | 30x1   | seed 42   | 0.9993      | 0.9976                    | 0.9981            |
| Montgomery | 15x2   | seed 42   | 0.9995      | 0.9986                    | 0.9986            |
| Montgomery | 30x1   | seed 42   | 0.9995      | 0.9989                    | 0.9991            |

These are VALIDATION figures, not held-out test figures. The cross-site test collections contain no genomic patients at all, so this head cannot be scored on them. Do not report these as test AUC.
