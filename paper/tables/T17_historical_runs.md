**Table 17. Superseded runs, retained for the before/after of the genomic fix only.**

| Run             | Centralised | Federated, modality-aware | Federated, FedAvg |
|-----------------|-------------|---------------------------|-------------------|
| aug2_shenzhen   | 0.696       | 0.7248                    | 0.6944            |
| aug2_montgomery | 0.8078      | 0.8162                    | 0.8019            |
| fold_shenzhen   | 0.6802      | 0.7338                    | 0.7378            |
| fold_montgomery | 0.7608      | 0.8254                    | 0.8052            |

aug2_* were trained while a bug fed the genomic encoder a zero-filled matrix. Do NOT cite any genomic or resistance figure from these directories as a current result.
