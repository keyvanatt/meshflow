# Exp. 1: how the trained MeshFlow model handles duplicated vertices

A triangle soup stores every mesh vertex once per incident triangle. These experiments measure what the
pretrained bench checkpoint does with those copies, and with neighbouring points in general. No training.

- Checkpoint: `output/120m-ot-v-bench/checkpoints/last.pt` (EMA weights, velocity prediction, OT coupling).
  Download it as in [README.single-gpu.md](../../README.single-gpu.md).
- Data: ShapeNet bench test split (56 meshes, 60 to 798 faces).
- Distances are fractions of the bounding-box size. The paper's merge threshold (0.015 in [-0.95, 0.95]) is 0.0079 on that scale.

## Reproduce

```bash
uv run python tools/exp1_copy_diagnostics.py --parts A --seeds 3   # one-step metrics (~15 min)
uv run python tools/exp1_copy_diagnostics.py --parts B,C,D         # Jacobians, integration, generation
uv run python tools/exp1_copy_diagnostics.py --parts B2,C          # finite-difference Jacobians, per-slot integration
uv run python tools/exp1_copy_diagnostics.py --parts E             # influence of neighbours (~40 min)
uv run python tools/exp1_copy_diagnostics.py --parts C,D --shift 0.3 # C, D with the inference time shift (~5 min)
uv run python tools/exp1_export_tables.py                          # results/dash/*.json tables
```

Raw outputs are in [results/](results/): one JSON per run plus its log.

## Parts

| Part | What it measures |
|---|---|
| A | One forward pass at a known x_t: contraction c(t) of the relative velocity between copies (ideal 1), one-step estimate error vs leaving x_t as is, error coherence kappa for copies vs distinct vertex pairs binned by distance |
| B | Autograd Jacobian norms: influence of a vertex's copy vs the other slots of the copy's face |
| B2 | Same with signed finite differences, steps 0.05 and 0.2 tokens, against the ideal pull 1/(2t(1-t)) |
| C | Euler integration from a known x_t0 to t = 1, no post-processing: gaps between true copies, and whether each slot's nearest neighbour is a true copy |
| D | Free generation: distance from each slot to the nearest slot of another face |
| E | Influence on a vertex's velocity of one copy, one nearby / far vertex, a whole adjacent / nearby / far face, and the whole rest of the shape |

## Findings (bench, one checkpoint)

1. The high-t regime is barely trained (logit-normal t: 1.4% of draws above 0.9, 0.16% above 0.95). Contraction falls
   from 0.91 (t = 0.5) to 0.30 (t = 0.99), and from t = 0.98 the one-step estimate is no better than x_t itself.
2. Copies are not coordinated. Their errors are no more coherent than those of distinct vertices at similar distance,
   and the pull of a vertex toward its copy is 0.00 to 0.03 against an ideal of 2 to 25 (both finite-difference steps).
3. Vertices still end up clustered, but often with a different partner: integrating from t0 = 0.5, 89% of slots have a
   neighbour under the merge threshold, and only 23% of those nearest neighbours are the original copy.
4. Interaction between neighbouring points exists but is faint (part E): a whole adjacent face weighs 0.4 to 0.6% of
   the vertex's own term at every t, and a copy weighs no more than any nearby distinct vertex. Adjacency matters early
   and fades: an adjacent face pulls 5 times more than a non-adjacent face at the same distance at t = 0.5, 3 times at
   t = 0.8, and the same at t = 0.95, where the interaction depends on distance only. Early on, the largest cross-face
   effect is global: when the rest of the shape moves, the vertex moves the opposite way (-0.30 at t = 0.5, -0.43 at
   t = 0.8), consistent with a re-centring prior from the always-centred training shapes; at t = 0.95 it is no longer
   significant.

| Part E, follow coefficient (trace/3) | t = 0.5 | t = 0.8 | t = 0.95 |
|---|---|---|---|
| The vertex itself | -1.53 | -3.64 | -8.38 |
| One copy | +0.0033 | +0.0060 | +0.0118 |
| One distinct nearby vertex | +0.0032 | +0.0048 | +0.0159 |
| Whole adjacent face | +0.0095 | +0.0132 | +0.042 |
| Whole nearby non-adjacent face | +0.0017 | +0.0045 | +0.040 |
| Whole far face | -0.0032 | -0.0038 | -0.0136 |
| All other faces together | -0.30 | -0.43 | +0.30 (not significant) |

Caveats: one category; one noise seed for parts B to E; part E uses 8 meshes and its standard errors treat targets as independent; Jacobians are first-order sensitivities at single points of the flow.
