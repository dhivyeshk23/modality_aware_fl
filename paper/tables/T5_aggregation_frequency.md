**Table 5. Effect of synchronisation frequency at matched local compute.**

| Fold       | Rule                      | 15 rounds x 2 epochs | 30 rounds x 1 epoch | Change           |
|------------|---------------------------|----------------------|---------------------|------------------|
| Shenzhen   | Federated, modality-aware | 0.706                | 0.7649              | 0.0589           |
| Shenzhen   | Federated, FedAvg         | 0.6831               | 0.7166              | 0.0335           |
| Montgomery | Federated, modality-aware | 0.8166               | 0.8172              | 0.0006           |
| Montgomery | Federated, FedAvg         | 0.8306               | 0.8241              | -0.0065          |
| mean ± sd  |                           |                      |                     | +0.0217 ± 0.0303 |

Local compute is matched: 30 local epochs either way. Communication is NOT matched - 10.37 GB uploaded against 5.19 GB, because every round costs a full model exchange.
