"""Export Exp. 1 results (output/exp1/*.json, plus B2 lines from the log while that run is
unfinished) as one JSON file per table, {rows, meta}, for the results dashboard."""
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'output', 'exp1')
DST = os.path.join(OUT, 'dash')
os.makedirs(DST, exist_ok=True)


def load(name):
    p = os.path.join(OUT, name)
    return json.load(open(p)) if os.path.exists(p) else None


A = load('exp1_A.json')
BCD = load('exp1_BCD.json')
B2C = load('exp1_B2C.json')
code = {
    'diag': open(os.path.join(ROOT, 'tools', 'exp1_copy_diagnostics.py'), encoding='utf-8').read(),
    'export': open(os.path.join(ROOT, 'tools', 'exp1_export_tables.py'), encoding='utf-8').read(),
}
base_meta = [
    {'label': 'Checkpoint', 'value': 'output/120m-ot-v-bench/checkpoints/last.pt (EMA weights; velocity prediction, OT coupling)'},
    {'label': 'Data', 'value': 'ShapeNet bench (02828884) test split, 56 meshes, 60-798 faces'},
    {'label': 'exp1_copy_diagnostics.py', 'value': code['diag'], 'type': 'code', 'lang': 'python'},
    {'label': 'exp1_export_tables.py', 'value': code['export'], 'type': 'code', 'lang': 'python'},
]


def write(name, rows, extra_meta):
    with open(os.path.join(DST, name + '.json'), 'w') as f:
        json.dump({'rows': rows, 'meta': extra_meta + base_meta}, f, indent=1)
    print(name, len(rows))


# one-step metrics (part A, fp32, 3 noise seeds)
write('onestep', [dict(
    t=r['t'], train_share_above_t=round(r['train_mass_above_t'], 5), contraction_c=round(r['slope_c'], 4),
    copy_gap_closed=round(1 - r['x1hat_copy_gap_med'] / r['xt_copy_gap_med'], 4),
    model_err_med=round(r['x1hat_vert_err_med'], 5), identity_err_med=round(r['identity_vert_err_med'], 5),
    rel_err_velocity=round(r['rel_err_abs_v'], 4), rel_err_copy_rel_velocity=round(r['rel_err_copy_dv'], 4),
    kappa_copy=round(r['kappa_copy'], 4), kappa_edge=round(r['kappa_edge'], 4),
    kappa_same_face=round(r['kappa_same'], 4), kappa_random=round(r['kappa_rand'], 4))
    for r in A['A_fp32']], [{'label': 'Part', 'value': 'A: single forward pass at known x_t, 3 noise seeds, fp32, no CFG'}])

# kappa: copies vs distinct pairs binned by clean-data distance
krows = []
for r in A['A_fp32']:
    krows.append(dict(t=r['t'], pair_group='copies (distance 0)', bin_order=0, kappa=round(r['kappa_copy'], 4), n_pairs=None))
    for i, (b, (k, n)) in enumerate(r['kappa_distinct_by_dist'].items()):
        lo, hi = b.strip('[)').split(',')
        krows.append(dict(t=r['t'], pair_group=f'distinct {lo}-{hi}', bin_order=i + 1, kappa=round(k, 4), n_pairs=n))
write('kappa_by_distance', krows, [{'label': 'Part', 'value': 'A: error coherence kappa; distances are fractions of the bounding-box size'}])

# finite-difference Jacobians (B2): JSON when finished, otherwise parse the log
if B2C and 'B2' in B2C:
    b2 = [dict(t=r['t'], delta=r['delta_tokens'], selectivity=round(r['S_fd_geomean'], 3),
               coupling_to_copy=round(r['trace_copy_mean'], 4), coupling_to_other_slots=round(r['trace_other_mean'], 4),
               self_coupling=round(r['trace_self_mean'], 4), ideal_coupling_to_copy=round(r['ideal_trace_copy'], 3),
               ideal_self_coupling=round(r['ideal_trace_self'], 3)) for r in B2C['B2']]
else:
    pat = re.compile(r"\[B2 d=([\d.]+)\] t=([\d.]+) S_fd=([\d.]+).*?tr/3 copy=(-?[\d.]+) other=(-?[\d.]+) self=(-?[\d.]+) \| ideal copy=(-?[\d.]+) self=(-?[\d.]+)")
    b2 = []
    for line in open(os.path.join(OUT, 'log_B2C.txt'), encoding='utf-8', errors='ignore'):
        m = pat.search(line)
        if m:
            d, t, s, c, o, sf, ic, isf = map(float, m.groups())
            b2.append(dict(t=t, delta=d, selectivity=s, coupling_to_copy=c, coupling_to_other_slots=o,
                           self_coupling=sf, ideal_coupling_to_copy=ic, ideal_self_coupling=isf))
write('jacobian_fd', b2, [{'label': 'Part', 'value': 'B2: central finite differences, step delta in token units (0.05 = 0.0094 of the bbox), mean trace/3 over 24 targets x 8 meshes'}])

write('jacobian_autograd', [dict(
    t=r['t'], selectivity=round(r['S_geomean'], 3), share_selectivity_over_2=round(r['frac_S_gt_2'], 3),
    norm_copy=round(r['J_copy_med'], 3), norm_other_slots=round(r['J_other_in_copy_face_med'], 3),
    norm_self=round(r['J_self_med'], 2), norm_sibling=round(r['J_sibling_med'], 2), norm_far=round(r['J_far_med'], 3))
    for r in BCD['B']], [{'label': 'Part', 'value': 'B: autograd Jacobian Frobenius norms (medians), 24 targets x 8 meshes'}])

crow = (B2C or {}).get('C') or BCD['C']
write('integration', [dict(
    t0=r['t0'], copy_gap_med=round(r['gap_med'], 5), copy_gap_p90=round(r['gap_p90'], 5),
    share_pairs_under_merge=round(r['frac_gap_lt_paper_merge'], 4), vertex_err_med=round(r['vert_err_med'], 5),
    kappa_copy=round(r['kappa_copy'], 4),
    share_slots_true_copy_under_merge=r.get('slot_frac_nearest_true_copy_lt_merge'),
    share_slots_any_neighbor_under_merge=r.get('slot_frac_nn_lt_merge'),
    share_slots_nn_is_true_copy=r.get('slot_frac_nn_is_true_copy')) for r in crow],
    [{'label': 'Part', 'value': 'C: start from known x_t0, Euler on the 50-step sampler grid, bf16, no CFG, no denoiser or welding'},
     {'label': 'Merge threshold', 'value': '0.0079 of the bbox (the paper\'s 0.015 in [-0.95, 0.95])'}])

write('generation', [dict(
    source=r['source'].replace('generated_cfg', 'generated, CFG ').replace('ground_truth', 'ground truth'),
    nn_dist_med=round(r['nn_med'], 6), share_under_0_001=round(r['frac_lt_1em3'], 4),
    share_under_merge=round(r['frac_lt_paper_merge'], 4), share_under_0_02=round(r['frac_lt_2em2'], 4))
    for r in BCD['D']], [{'label': 'Part', 'value': 'D: 16 unconditional samples per setting, 50 Euler steps, bf16; distance from each vertex slot to the nearest slot of another face'}])
