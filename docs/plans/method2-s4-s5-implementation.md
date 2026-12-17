# M2-S4 / M2-S5 implementation

The new groups are an additive extension for `insulator-4cls-no-glassdirty`.
The existing S1-S3 manifest, model YAMLs and experiment results are unchanged.

| Group | P2 | P3 | Fusion | Encoder | Neck | Decoder |
|---|---|---|---|---|---|---|
| M2-S4 | C2f_LSBlock | C2f | None | LRSA | RFPN | RTDETRDecoder |
| M2-S5 | C2f_LSBlock | C2f | P2P3DetailFusion | LRSA | RFPN | RTDETRDecoder |

S4 isolates moving LSBlock from P3 to P2 relative to S1. S5 adds a residual,
learnably weighted P2-P3 fusion. P5 (backbone layer 8) remains the LRSA input;
the fused feature only replaces the P3 lateral input to RFPN.

`P2P3DetailFusion` downsamples P2 with a 3x3 depthwise convolution at stride 2,
aligns channels, learns normalized positive fusion weights, refines the weighted
sum with a depthwise-separable block, then adds it to P3 through a residual scale
initialized to 0.1. The module is registered in `block.py`, exported through
the existing wildcard import, and handled explicitly by `parse_model()`.

The [local experiment plan](method2-insulator-4cls-no-glassdirty.md#4-s4s5-后续正式实验) records the 220-epoch settings, preflight, queue and artifact paths. The [combined report](../reports/insulator-4cls-ng-combined.md#15-方法二-m2-s1-至-s5-本机结果) records the completed evaluations.
