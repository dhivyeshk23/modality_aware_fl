**Table 6. Calibrated operating points, threshold chosen on validation for 90% sensitivity.**

| Run                  | Variant                   | Threshold | Sensitivity | Specificity | PPV    | NPV    | Meets WHO triage target |
|----------------------|---------------------------|-----------|-------------|-------------|--------|--------|-------------------------|
| within_shenzhen      | Centralised               | 0.0393    | 0.901       | 0.8061      | 0.8273 | 0.8876 | True                    |
| gen_shenzhen         | Centralised               | 0.9865    | 0.0595      | 1.0         | 1.0    | 0.5078 | False                   |
| gen_shenzhen         | Federated, FedAvg         | 0.9671    | 0.131       | 0.9601      | 0.7719 | 0.5174 | False                   |
| gen_shenzhen         | Federated, modality-aware | 0.993     | 0.0595      | 0.9939      | 0.9091 | 0.5062 | False                   |
| genseed1337_shenzhen | Centralised               | 0.9988    | 0.0774      | 1.0         | 1.0    | 0.5126 | False                   |
| genseed1337_shenzhen | Federated, FedAvg         | 0.992     | 0.0833      | 1.0         | 1.0    | 0.5142 | False                   |
| genseed1337_shenzhen | Federated, modality-aware | 0.9852    | 0.0476      | 1.0         | 1.0    | 0.5046 | False                   |
| le1_shenzhen         | Centralised               | 0.9865    | 0.0595      | 1.0         | 1.0    | 0.5078 | False                   |
| le1_shenzhen         | Federated, FedAvg         | 0.9713    | 0.0952      | 0.9969      | 0.9697 | 0.5167 | False                   |
| le1_shenzhen         | Federated, modality-aware | 0.996     | 0.0685      | 0.9939      | 0.92   | 0.5086 | False                   |
| gen_montgomery       | Centralised               | 0.9986    | 0.0         | 1.0         |        | 0.5797 | False                   |
| gen_montgomery       | Federated, FedAvg         | 0.9406    | 0.0172      | 1.0         | 1.0    | 0.5839 | False                   |
| gen_montgomery       | Federated, modality-aware | 0.9832    | 0.0345      | 1.0         | 1.0    | 0.5882 | False                   |
| le1_montgomery       | Centralised               | 0.9986    | 0.0         | 1.0         |        | 0.5797 | False                   |
| le1_montgomery       | Federated, FedAvg         | 0.9693    | 0.0345      | 1.0         | 1.0    | 0.5882 | False                   |
| le1_montgomery       | Federated, modality-aware | 0.9922    | 0.1034      | 1.0         | 1.0    | 0.6061 | False                   |

The threshold is not 0.5 and is not shared between runs. A sensitivity quoted without its threshold is unanchored.
