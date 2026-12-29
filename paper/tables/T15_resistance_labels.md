**Table 15. Derivation of the binary resistance label.**

| type_of_resistance | 0.0  | 1.0  | nan  |
|--------------------|------|------|------|
| MDR non XDR        | 0    | 2006 | 0    |
| Mono DR            | 0    | 0    | 336  |
| Poly DR            | 0    | 0    | 114  |
| Pre-XDR            | 0    | 438  | 0    |
| Sensitive          | 1377 | 0    | 0    |
| XDR                | 0    | 322  | 0    |
|                    | 0    | 0    | 5000 |

Mono-DR and Poly-DR are excluded rather than assigned to a class, so this head discriminates MDR-or-worse from fully sensitive.
