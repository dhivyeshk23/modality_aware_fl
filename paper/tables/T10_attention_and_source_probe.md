**Table 10. Grad-CAM border audit (n = 120) and linear source probe (n = 1500).**

| Run                  | Grad-CAM checkpoint | Border ratio (>1 favours border) | Border-favouring images | Source-probe accuracy | Source-probe chance |
|----------------------|---------------------|----------------------------------|-------------------------|-----------------------|---------------------|
| within_shenzhen      | centralised         | 0.656                            | 24.2%                   |                       |                     |
| gen_shenzhen         | centralised         | 1.287                            | 71.7%                   | 0.79                  | 0.472               |
| genseed1337_shenzhen | federated_fedavg    | 0.968                            | 45.8%                   | 0.797                 | 0.472               |
| le1_shenzhen         | centralised         | 1.287                            | 71.7%                   | 0.79                  | 0.472               |
| gen_montgomery       | federated_fedavg    | 0.382                            | 15.8%                   | 0.791                 | 0.413               |
| le1_montgomery       | federated_fedavg    | 0.45                             | 10.0%                   | 0.791                 | 0.413               |

A border ratio above 1 means the model weighted image margins more than lung fields. The within-source control behaves correctly; the cross-site models do not. Report both.
