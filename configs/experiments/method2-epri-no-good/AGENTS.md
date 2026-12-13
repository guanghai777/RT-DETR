# AGENTS.md — Method 2 implementation and server execution

You are working in guanghai777/RT-DETR on the frozen three-group M2 design.

## Shared execution rules

Follow the repository-root `AGENTS.md` for environment checks, command records,
log locations, background processes, collaboration and delivery. These rules also
apply when working on the M2 runner, preflight scripts and framework modules
outside this configuration directory. This file adds M2-specific constraints;
the current design and execution instructions are maintained in
`docs/plans/method2-epri-no-good.md`. Historical plans are not execution authority.

## Hard constraints

- Only formal experiments: M2-S1, M2-S2, M2-S3; one 220-epoch formal training per group.
- Do not resurrect old M2-001–M2-004 neck screening or M2-005 numbering.
- Only Backbone and Encoder differ between groups.
- Neck is the Method-1 RFPN in all three YAMLs; Decoder is the original RTDETRDecoder [nc, 256, 300, 4, 8, 3].
- Dataset is EPRI_v11_mirror4_no_good, 3 classes in the order broken/flash/string. Do not modify data or splits.
- Do not modify Method-1 model YAMLs, Method-1 results, train.py global hyperparameters, ultralytics/cfg/default.yaml, or configs/experiments/server.env unless a concrete bug requires it and the user approves.
- Future experiments use save_period=20 through completed epoch 140, then save every 5 completed epochs: 20,40,...,140,145,150,...,220. Archive all 23 intermediate checkpoints, best/last and corresponding milestone metrics. Use completed_epoch=self.epoch+1; never fabricate missing historical checkpoints or alter completed-run archives.
- Do not launch formal training from Codex. Do not commit or push without the user's explicit final approval.

## Frozen model matrix

- S1: P2 C2f; P3 C2f_LSBlock; P4 C2f_LGLB x1; P5 C2f_LGLB x3; LRSA.
- S2: same Backbone as S1; LRSA-DPB.
- S3: P2/P3 C2f_LSBlock; P4 C2f_LGLB x1; P5 C2f_LGLB x3; LRSA-DPB.

## LRSA-DPB implementation requirements

- Extend LRSA; do not replace it with DPB_Attention and do not alter the original LRSA path.
- Keep LRSA's Q/K/V projections, adaptive pooling, depthwise local convolutions, LayerNorm, projection and bilinear upsampling.
- Generate DPB from the actual adaptive-pooling bin centers for Q and each K/V scale, in the same token order as LRSA concatenation.
- Add bias to attention logits before softmax.
- At 640 input / 20x20 Encoder feature map: Q=256 tokens, K/V=237 tokens, 8 heads, bias shape [1, 8, 256, 237].
- Register the new Encoder in transformer.py exports and tasks.py parse_model.

## Required checks (do not start training)

From repository root in the intended training environment:

```bash
python -m compileall -q train.py val.py ultralytics/engine/trainer.py ultralytics/nn/extra_modules/transformer.py ultralytics/nn/tasks.py scripts/check_method2_models.py scripts/run_method2_series.py
python scripts/check_method2_models.py --batch 16 --device 0 --json-out runs/server-check/method2-b16.json
python scripts/run_method2_series.py --dry-run
```

If batch 16 fails for any model, determine one shared lower batch and rerun the preflight for all three. Do not train a subset at a different batch. The JSON report must be generated on the target server from the same Git HEAD and runtime; the queue runner verifies commit, Python/PyTorch/CUDA/Triton/timm/GPU, batch and device.

## Formal execution

Only after the user confirms preflight results, the user may run:

```bash
python -u scripts/run_method2_series.py --skip-preflight --preflight-json runs/server-check/method2-b16.json
```

The series runner performs one full training per model, then val and test using that run's best.pt. It stops on any failure and refuses to overwrite existing run directories.
