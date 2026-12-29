**Table 11. Patient, file and pixel-level overlap between train and test.**

| Split             | Max patient overlap | Max file overlap | Confirmed duplicate images | Max cross-split correlation | Passed |
|-------------------|---------------------|------------------|----------------------------|-----------------------------|--------|
| cross_montgomery  | 0                   | 0                | 0                          | 0.8861                      | True   |
| cross_shenzhen    | 0                   | 0                | 0                          | 0.8891                      | True   |
| within_montgomery | 0                   | 0                | 0                          | 0.9134                      | True   |
| within_shenzhen   | 0                   | 0                | 0                          | 0.9192                      | True   |

Candidates are found by perceptual hash and confirmed by pixel correlation against a 0.95 bar; hashing alone falsely flagged half the test set, which is why confirmation is required.
