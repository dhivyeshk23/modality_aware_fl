**Table 4. Dispersion of held-out TB AUC across configurations.**

| Method                    | Mean   | SD across configs | Range across configs | Range on fold B |
|---------------------------|--------|-------------------|----------------------|-----------------|
| Centralised               | 0.7762 | 0.034             | 0.0821               | 0.0444          |
| Federated, modality-aware | 0.7707 | 0.0474            | 0.1112               | 0.0589          |
| Federated, FedAvg         | 0.7695 | 0.0662            | 0.1475               | 0.1099          |

Modality-aware aggregation does not predict better than FedAvg; it predicts more consistently, which is what a rule that prevents one client's untrained encoder dominating a round should do.
