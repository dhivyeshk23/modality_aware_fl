**Table 7. Degradation as modalities are dropped at random at inference.**

| Run            | Drop rate | TB AUC | Accuracy |
|----------------|-----------|--------|----------|
| gen_shenzhen   | 0.0       | 0.706  | 0.5982   |
| gen_shenzhen   | 0.25      | 0.6597 | 0.5861   |
| gen_shenzhen   | 0.5       | 0.5928 | 0.5378   |
| gen_shenzhen   | 0.8       | 0.5224 | 0.5106   |
| gen_montgomery | 0.0       | 0.8166 | 0.6522   |
| gen_montgomery | 0.25      | 0.673  | 0.5435   |
| gen_montgomery | 0.5       | 0.5935 | 0.5072   |
| gen_montgomery | 0.8       | 0.5804 | 0.5      |

Measured on the modality-aware federated model.
