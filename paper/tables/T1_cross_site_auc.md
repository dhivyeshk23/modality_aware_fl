**Table 1. Held-out TB AUC on an entirely unseen collection.**

| Fold       | Rounds x local epochs | Seed      | Centralised | Federated, modality-aware | Federated, FedAvg | Run directory        |
|------------|-----------------------|-----------|-------------|---------------------------|-------------------|----------------------|
| Shenzhen   | 15 x 2                | seed 42   | 0.77        | 0.706                     | 0.6831            | gen_shenzhen         |
| Shenzhen   | 15 x 2                | seed 1337 | 0.7256      | 0.7487                    | 0.793             | genseed1337_shenzhen |
| Shenzhen   | 30 x 1                | seed 42   | 0.77        | 0.7649                    | 0.7166            | le1_shenzhen         |
| Montgomery | 15 x 2                | seed 42   | 0.8078      | 0.8166                    | 0.8306            | gen_montgomery       |
| Montgomery | 30 x 1                | seed 42   | 0.8078      | 0.8172                    | 0.8241            | le1_montgomery       |

Shenzhen n = 662, Montgomery n = 138. The two 30x1 rows share their centralised baseline with the corresponding 15x2 row, because aggregation frequency does not affect centralised training.
