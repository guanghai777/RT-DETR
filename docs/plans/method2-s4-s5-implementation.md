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

Run from the repository root:

```bash
python scripts/check_method2_models.py \
  --config configs/experiments/method2-insulator-4cls-no-glassdirty/experiments-s4-s5.yaml \
  --batch 4 --device 0 \
  --json-out runs/local-check/method2-s4-s5-b4.json

python scripts/run_method2_local_series.py \
  --config configs/experiments/method2-insulator-4cls-no-glassdirty/experiments-s4-s5.yaml \
  --batch 4 --workers 1 --device 0
```

The formal runner performs its own preflight when no passed report is supplied.
Use `--dry-run` to check the training CLI before starting epochs. For a server,
override batch/workers/device consistently for both groups (e.g. batch 16).

The runner records runtime, Git commit, source hashes, commands and logs; trains
each group once; evaluates best.pt on val and test; and archives best/last/
milestone weights with SHA256. It stops on failure and refuses overwrites.
