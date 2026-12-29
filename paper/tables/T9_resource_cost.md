**Table 9. Compute and communication cost.**

| Fold       | Config | Variant                   | Clients | Rounds or epochs | Wall-clock (s) | Upload (GB) |
|------------|--------|---------------------------|---------|------------------|----------------|-------------|
| Shenzhen   | 15x2   | Centralised               |         | 12               | 622            |             |
| Shenzhen   | 15x2   | Federated, modality-aware | 10.0    | 15               | 963            | 5.19        |
| Shenzhen   | 15x2   | Federated, FedAvg         | 10.0    | 15               | 959            | 5.19        |
| Shenzhen   | 15x2   | Centralised               |         | 12               | 551            |             |
| Shenzhen   | 15x2   | Federated, modality-aware | 10.0    | 15               | 1288           | 5.19        |
| Shenzhen   | 15x2   | Federated, FedAvg         | 10.0    | 15               | 962            | 5.19        |
| Shenzhen   | 30x1   | Centralised               |         | 12               | 650            |             |
| Shenzhen   | 30x1   | Federated, modality-aware | 10.0    | 30               | 1077           | 10.37       |
| Shenzhen   | 30x1   | Federated, FedAvg         | 10.0    | 30               | 1070           | 10.37       |
| Montgomery | 15x2   | Centralised               |         | 12               | 556            |             |
| Montgomery | 15x2   | Federated, modality-aware | 10.0    | 15               | 1007           | 5.19        |
| Montgomery | 15x2   | Federated, FedAvg         | 10.0    | 15               | 1176           | 5.19        |
| Montgomery | 30x1   | Centralised               |         | 12               | 567            |             |
| Montgomery | 30x1   | Federated, modality-aware | 10.0    | 30               | 1085           | 10.37       |
| Montgomery | 30x1   | Federated, FedAvg         | 10.0    | 30               | 1076           | 10.37       |

Measured on one RTX 3050 laptop GPU, 6 GB. Upload is the total across all clients and rounds.
