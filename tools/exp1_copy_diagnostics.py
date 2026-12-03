"""
Exp. 1 -- cross-triangle copy diagnostics on a pretrained MeshFlow checkpoint.

No training. Uses test meshes with known connectivity, so the "copies" of each
mesh vertex in the triangle soup are known exactly.

Metrics
  A. One-step (single forward pass at a known x_t, OT-coupled noise as in training):
     - contraction slope c(t) = <dv, du> / |du|^2 over copy pairs (ideal 1),
       where du = u_a - u_b = -(x0_a - x0_b) for copies.
     - one-step x1-estimate  x1_hat = x_t + (1-t) v.  Copy gap |x1_hat_a - x1_hat_b|
       (ideal 0) vs per-vertex error |x1_hat - x1|.
     - error coherence kappa = E|e_a - e_b|^2 / E(|e_a|^2 + |e_b|^2), e = x1_hat - x1.
       kappa = 1: errors of the two slots are independent; 0: perfectly shared.
       Computed for copy pairs and for controls (edge-adjacent distinct vertices,
       same-face pairs, random far pairs).
  B. Jacobian selectivity: for target slot a and an adjacent face i holding a's copy b*,
     S = |dv_a/dx_b*|_F / mean_{b in face i, b != b*} |dv_a/dx_b|_F.
     A slot-blind cross-face channel gives S = 1. Heuristic ideal coupling for a
     certain copy pair: |I / (2 t (1-t))|_F.
  C. Partial integration ("SDEdit") from x_t0 with the sampler's Euler grid; final
     copy gaps with known pairs, before any denoiser / welding.
  D. Unconditional generation; raw (pre-weld) nearest-other-face-slot distances,
     compared with ground-truth test meshes.

All distances reported as fraction of the bbox max extent (token units / (2/std)).
"""
import argparse
import itertools
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from scipy.spatial import cKDTree

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from models.equidit import DiT  # noqa: E402
from utils.ot_utils import optimal_sum_numpy  # noqa: E402

STD = 0.3762
TOK_PER_UNIT = 2.0 / STD          # token = unit-extent coord * TOK_PER_UNIT
PAPER_MERGE = 0.015 / 1.9          # paper's merge threshold in unit-extent
DIST_BINS = [0.0, 0.005, 0.01, 0.02, 0.05, 0.1]  # unit-extent bins for distinct-pair control


# --------------------------------------------------------------------------- data
def load_test_meshes(data_path, max_faces):
    split = np.load(os.path.join(data_path, 'split', 'test.npz'), allow_pickle=True)['npz_list'].tolist()
    meshes = []
    for item in split:
        p = os.path.join(data_path, 'objaverse_occ_v5_ids', item['uid'] + '.npz')
        if not os.path.exists(p):
            continue
        d = np.load(p, allow_pickle=True)
        n = int(d['faces_num'])
        if 20 < n < max_faces:
            meshes.append(dict(uid=item['uid'], V=np.asarray(d['vertices'], np.float64),
                               F=np.asarray(d['faces'], np.int64)))
    return meshes


def normalize_vertices(V):
    # same as ObjaverseDataset.__getitem__ without scale/rot augmentation
    b = np.array([V.min(0), V.max(0)])
    V = V - (b[0] + b[1])[None] / 2
    V = V / (b[1] - b[0]).max()
    return V.clip(-0.5, 0.5)


def make_sample(mesh, rng):
    """Return tokens x1 [N,3,3], OT noise x0 [N,3,3], vertex ids vid [N,3] (position-merged)."""
    V = normalize_vertices(mesh['V'])
    F = mesh['F']
    # merge exactly coincident vertices -> weld-relevant identity
    _, pos_id = np.unique(np.round(V, 7), axis=0, return_inverse=True)
    vid = pos_id.reshape(-1)[F]
    N = F.shape[0]
    perm = rng.permutation(N)
    rot = np.array([[0, 1, 2], [1, 2, 0], [2, 0, 1]])[rng.integers(0, 3, N)]
    vid = vid[perm][np.arange(N)[:, None], rot]
    soup = V[F][perm][np.arange(N)[:, None], rot]
    x1 = soup / STD * 2.0
    noise = rng.standard_normal(x1.shape)
    x0 = optimal_sum_numpy(x1, noise, optimal=True)
    return x1.astype(np.float32), x0.astype(np.float32), vid


def build_pairs(vid, rng, max_pairs=20000):
    N = vid.shape[0]
    flat = vid.reshape(-1)
    face = np.repeat(np.arange(N), 3)
    groups = defaultdict(list)
    for s, v in enumerate(flat):
        groups[v].append(s)
    copy = [(a, b) for slots in groups.values() for a, b in itertools.combinations(slots, 2) if face[a] != face[b]]
    edges = set()
    for f in vid:
        for i, j in ((0, 1), (1, 2), (0, 2)):
            if f[i] != f[j]:
                edges.add((min(f[i], f[j]), max(f[i], f[j])))
    edge = []
    for (u, w) in edges:
        for a in groups[u]:
            for b in groups[w]:
                if face[a] != face[b]:
                    edge.append((a, b))
    same = [(3 * k + i, 3 * k + j) for k in range(N) for i, j in ((0, 1), (1, 2), (0, 2)) if vid[k, i] != vid[k, j]]
    m = 3 * N
    ra, rb = rng.integers(0, m, 4 * max_pairs), rng.integers(0, m, 4 * max_pairs)
    keep = (face[ra] != face[rb]) & (flat[ra] != flat[rb])
    rand = list(zip(ra[keep][:max_pairs], rb[keep][:max_pairs]))

    def sub(p):
        p = np.asarray(p, np.int64).reshape(-1, 2)
        if len(p) > max_pairs:
            p = p[rng.choice(len(p), max_pairs, replace=False)]
        return p
    return dict(copy=sub(copy), edge=sub(edge), same=sub(same), rand=sub(rand)), groups, face


# --------------------------------------------------------------------------- model
def build_model(ckpt_path, device):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    m = ck['config']['model']
    model = DiT(hidden_dim=m['hidden_dim'], num_heads=m['num_heads'], max_length=m['max_length'],
                num_layers=m['num_layers'], gradient_checkpointing=False,
                use_coord_encoding=m['use_coord_encoding'], version=m['version'], pe_freq=m['pe_freq'],
                mixed_precision=m.get('mixed_precision', 'bf16'), use_dit_like_pe=m['use_dit_like_pe'],
                face_cond=m['face_cond'], face_bin=m['face_bin'], use_rmsnorm=m.get('use_rmsnorm', False),
                use_qknorm=m.get('use_qknorm', False))
    model.load_state_dict(ck['ema'])
    return model.to(device).eval(), ck['config']


def velocity(model, x, t, amp, cfg_scale=1.0):
    """x: [B,N,9] tensor; t float or [B]. Conditional on y = N (true face count)."""
    B, N, _ = x.shape
    tt = torch.full((B,), float(t), device=x.device) if not torch.is_tensor(t) else t
    y = torch.full((B,), N, device=x.device, dtype=torch.long)
    mask = torch.ones(B, N, dtype=torch.bool, device=x.device)
    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=amp):
        if cfg_scale == 1.0:
            v = model(x, tt, y, mask=mask)
        else:
            v = model.forward_with_cfg(torch.cat([x, x]), torch.cat([tt, tt]), y, mask=mask,
                                       cfg_scale=cfg_scale)[:B]
    return v.float()


# --------------------------------------------------------------------------- metrics
def pair_stats(e, P):
    """e: [3N,3] error vectors; returns kappa and median |e_a - e_b| (unit extent)."""
    if len(P) == 0:
        return None
    d = e[P[:, 0]] - e[P[:, 1]]
    num = (d ** 2).sum()
    den = (e[P[:, 0]] ** 2).sum() + (e[P[:, 1]] ** 2).sum()
    return dict(kappa=float(num / den), med_diff=float(np.median(np.linalg.norm(d, axis=1)) / TOK_PER_UNIT))


def logit_normal_tail(tau):
    from math import erf, log, sqrt
    z = log(tau / (1 - tau))
    return 0.5 * (1 - erf(z / sqrt(2)))


def exp_A(model, meshes, ts, seeds, amp, device):
    rows = []
    for t in ts:
        acc = defaultdict(list)
        for si, seed in enumerate(seeds):
            rng = np.random.default_rng(seed)
            for mesh in meshes:
                x1, x0, vid = make_sample(mesh, rng)
                P, _, _ = build_pairs(vid, rng)
                xt = t * x1 + (1 - t) * x0
                N = x1.shape[0]
                with torch.no_grad():
                    v = velocity(model, torch.from_numpy(xt.reshape(1, N, 9)).to(device), t, amp)[0]
                v = v.cpu().numpy().reshape(3 * N, 3)
                u = (x1 - x0).reshape(3 * N, 3)
                x1h = xt.reshape(3 * N, 3) + (1 - t) * v
                e = x1h - x1.reshape(3 * N, 3)
                C = P['copy']
                dv, du = v[C[:, 0]] - v[C[:, 1]], u[C[:, 0]] - u[C[:, 1]]
                acc['dv_du'].append((dv * du).sum()); acc['du_du'].append((du ** 2).sum())
                acc['res'].append(((dv - du) ** 2).sum())
                acc['abs_res'].append(((v - u) ** 2).sum()); acc['abs_uu'].append((u ** 2).sum())
                acc['copy_gap'].append(np.linalg.norm(x1h[C[:, 0]] - x1h[C[:, 1]], axis=1) / TOK_PER_UNIT)
                acc['vert_err'].append(np.linalg.norm(e, axis=1) / TOK_PER_UNIT)
                acc['xt_gap'].append(np.linalg.norm(xt.reshape(-1, 3)[C[:, 0]] - xt.reshape(-1, 3)[C[:, 1]], axis=1) / TOK_PER_UNIT)
                acc['id_err'].append(np.linalg.norm((xt - x1).reshape(-1, 3), axis=1) / TOK_PER_UNIT)
                # distance-matched control: distinct cross-face pairs binned by clean-data distance
                pts = x1.reshape(-1, 3)
                face = np.repeat(np.arange(N), 3)
                flat = vid.reshape(-1)
                near = np.array(sorted(cKDTree(pts).query_pairs(DIST_BINS[-1] * TOK_PER_UNIT)), np.int64).reshape(-1, 2)
                near = near[(face[near[:, 0]] != face[near[:, 1]]) & (flat[near[:, 0]] != flat[near[:, 1]])]
                dd = np.linalg.norm(pts[near[:, 0]] - pts[near[:, 1]], axis=1) / TOK_PER_UNIT
                for bi in range(len(DIST_BINS) - 1):
                    Pk = near[(dd >= DIST_BINS[bi]) & (dd < DIST_BINS[bi + 1])]
                    if len(Pk):
                        d = e[Pk[:, 0]] - e[Pk[:, 1]]
                        acc[f'bin{bi}_num'].append((d ** 2).sum()); acc[f'bin{bi}_n'].append(len(Pk))
                        acc[f'bin{bi}_den'].append((e[Pk[:, 0]] ** 2).sum() + (e[Pk[:, 1]] ** 2).sum())
                for k in ('copy', 'edge', 'same', 'rand'):
                    Pk = P[k]
                    if len(Pk):
                        d = e[Pk[:, 0]] - e[Pk[:, 1]]
                        acc[f'{k}_num'].append((d ** 2).sum())
                        acc[f'{k}_den'].append((e[Pk[:, 0]] ** 2).sum() + (e[Pk[:, 1]] ** 2).sum())
        cg, ve, xg = map(np.concatenate, (acc['copy_gap'], acc['vert_err'], acc['xt_gap']))
        ide = np.concatenate(acc['id_err'])
        kbins = {f'[{DIST_BINS[b]},{DIST_BINS[b + 1]})': (float(sum(acc[f'bin{b}_num']) / sum(acc[f'bin{b}_den'])),
                                                         int(sum(acc[f'bin{b}_n'])))
                 for b in range(len(DIST_BINS) - 1) if acc[f'bin{b}_n']}
        row = dict(t=t, train_mass_above_t=logit_normal_tail(t),
                   slope_c=float(sum(acc['dv_du']) / sum(acc['du_du'])),
                   rel_err_copy_dv=float(np.sqrt(sum(acc['res']) / sum(acc['du_du']))),
                   rel_err_abs_v=float(np.sqrt(sum(acc['abs_res']) / sum(acc['abs_uu']))),
                   xt_copy_gap_med=float(np.median(xg)),
                   x1hat_copy_gap_med=float(np.median(cg)), x1hat_copy_gap_p90=float(np.percentile(cg, 90)),
                   x1hat_vert_err_med=float(np.median(ve)),
                   frac_copy_gap_lt_paper_merge=float((cg < PAPER_MERGE).mean()),
                   identity_vert_err_med=float(np.median(ide)),
                   rel_err_copy_dv_over_abs=float(np.sqrt(sum(acc['res']) / sum(acc['du_du'])) /
                                                  np.sqrt(sum(acc['abs_res']) / sum(acc['abs_uu']))),
                   kappa_distinct_by_dist=kbins)
        for k in ('copy', 'edge', 'same', 'rand'):
            row[f'kappa_{k}'] = float(sum(acc[f'{k}_num']) / sum(acc[f'{k}_den']))
        rows.append(row)
        print('    identity err med %.4f | kappa distinct by data dist: %s' % (
            row['identity_vert_err_med'], {k: round(v[0], 3) for k, v in kbins.items()}), flush=True)
        print(f"[A amp={amp}] t={t:.2f} c={row['slope_c']:.3f} gap_med={row['x1hat_copy_gap_med']:.4f} "
              f"err_med={row['x1hat_vert_err_med']:.4f} kappa copy/edge/same/rand="
              f"{row['kappa_copy']:.3f}/{row['kappa_edge']:.3f}/{row['kappa_same']:.3f}/{row['kappa_rand']:.3f}",
              flush=True)
    return rows


def exp_B(model, meshes, ts, targets_per_mesh, token_budget, device, seed=0):
    rows = []
    for t in ts:
        S_all, Jcopy, Jsib, Jself, Jfar, Jother = [], [], [], [], [], []
        rng = np.random.default_rng(seed)
        for mesh in meshes:
            x1, x0, vid = make_sample(mesh, rng)
            N = x1.shape[0]
            _, groups, face = build_pairs(vid, rng)
            flat = vid.reshape(-1)
            # candidate (a, b*) : copy in another face whose other two slots are not copies of a
            cands = []
            for slots in groups.values():
                for a in slots:
                    for b in slots:
                        if face[a] != face[b]:
                            fi = face[b]
                            others = [s for s in range(3 * fi, 3 * fi + 3) if s != b]
                            if all(flat[s] != flat[a] for s in others):
                                cands.append((a, b, others))
            if not cands:
                continue
            sel = rng.choice(len(cands), min(targets_per_mesh, len(cands)), replace=False)
            cands = [cands[i] for i in sel]
            # faces adjacent (sharing any vertex) to each target face -> "far" = not adjacent
            vfaces = defaultdict(set)
            for s, v in enumerate(flat):
                vfaces[v].add(face[s])
            xt = torch.from_numpy((t * x1 + (1 - t) * x0).reshape(1, N, 9)).to(device)
            per_batch = max(1, token_budget // (3 * N) // 3)  # targets per batch (3 rows each)
            for bstart in range(0, len(cands), per_batch):
                chunk = cands[bstart:bstart + per_batch]
                B = 3 * len(chunk)
                xb = xt.repeat(B, 1, 1).requires_grad_(True)
                v = velocity(model, xb, t, amp=False).reshape(B, 3 * N, 3)
                sel_out = torch.zeros_like(v)
                for r, (a, _, _) in enumerate(chunk):
                    for c in range(3):
                        sel_out[3 * r + c, a, c] = 1.0
                g, = torch.autograd.grad((v * sel_out).sum(), xb)
                g = g.detach().reshape(len(chunk), 3, 3 * N, 3).cpu().numpy()  # [T, out c, slot, in c]
                for r, (a, b, others) in enumerate(chunk):
                    J = g[r]
                    nrm = np.linalg.norm(J, axis=(0, 2))  # per input slot Frobenius
                    S_all.append(nrm[b] / np.mean(nrm[others]))
                    Jcopy.append(nrm[b]); Jother.append(np.mean(nrm[others])); Jself.append(nrm[a])
                    fa = face[a]
                    Jsib.append(np.mean([nrm[s] for s in range(3 * fa, 3 * fa + 3) if s != a]))
                    adj = set().union(*[vfaces[flat[s]] for s in range(3 * fa, 3 * fa + 3)])
                    far = np.array([f not in adj for f in face])
                    Jfar.append(nrm[far].mean() if far.any() else np.nan)
                del xb, v, g
                torch.cuda.empty_cache()
        S = np.array(S_all)
        row = dict(t=t, n_targets=len(S), S_geomean=float(np.exp(np.mean(np.log(S)))),
                   S_median=float(np.median(S)), frac_S_gt_2=float((S > 2).mean()),
                   J_copy_med=float(np.median(Jcopy)), J_other_in_copy_face_med=float(np.median(Jother)),
                   J_self_med=float(np.median(Jself)), J_sibling_med=float(np.median(Jsib)),
                   J_far_med=float(np.nanmedian(Jfar)),
                   J_ideal_copy_ref=float(np.sqrt(3) / (2 * t * (1 - t))))
        rows.append(row)
        print(f"[B] t={t:.2f} S_geo={row['S_geomean']:.2f} frac>2={row['frac_S_gt_2']:.2f} "
              f"|J| copy={row['J_copy_med']:.3f} other={row['J_other_in_copy_face_med']:.3f} "
              f"self={row['J_self_med']:.3f} sib={row['J_sibling_med']:.3f} far={row['J_far_med']:.4f} "
              f"ideal_ref={row['J_ideal_copy_ref']:.2f}", flush=True)
    return rows


def euler_grid(num_steps=50):
    return np.linspace(0.0, 1.0, num_steps)  # same as torchdiffeq grid in FlowMatching.sample


def time_shift(t, s):
    # same as LinearPath.compute_time_shift; inference.py feeds shift(t) to the model, solver stays on t
    return s * t / (1 + (s - 1) * t) if s > 0 else t


def integrate(model, x, t_from, amp, cfg_scale, grid, shift=0.0):
    g = grid[grid >= t_from - 1e-9]
    if g[0] > t_from + 1e-9:
        g = np.concatenate([[t_from], g])
    for t0, t1 in zip(g[:-1], g[1:]):
        with torch.no_grad():
            v = velocity(model, x, float(time_shift(t0, shift)), amp, cfg_scale)
        x = x + (t1 - t0) * v
    return x


def exp_C(model, meshes, t0s, seeds, amp, device, cfg_scale=1.0, shift=0.0):
    rows, grid = [], euler_grid(50)
    for t0 in t0s:
        gaps, errs, kap_num, kap_den = [], [], 0.0, 0.0
        nn_d, nn_is_copy, near_copy = [], [], []
        for seed in seeds:
            rng = np.random.default_rng(1000 + seed)
            for mesh in meshes:
                x1, x0, vid = make_sample(mesh, rng)
                P, _, _ = build_pairs(vid, rng)
                N = x1.shape[0]
                xt = torch.from_numpy((t0 * x1 + (1 - t0) * x0).reshape(1, N, 9)).to(device)
                out = integrate(model, xt, t0, amp, cfg_scale, grid, shift)[0].cpu().numpy().reshape(3 * N, 3)
                C = P['copy']
                gaps.append(np.linalg.norm(out[C[:, 0]] - out[C[:, 1]], axis=1) / TOK_PER_UNIT)
                e = out - x1.reshape(3 * N, 3)
                errs.append(np.linalg.norm(e, axis=1) / TOK_PER_UNIT)
                d = e[C[:, 0]] - e[C[:, 1]]
                kap_num += (d ** 2).sum(); kap_den += (e[C[:, 0]] ** 2).sum() + (e[C[:, 1]] ** 2).sum()
                # per slot: nearest true copy vs nearest other-face slot, and whether NN is a true copy
                face = np.repeat(np.arange(N), 3)
                flat = vid.reshape(-1)
                tree = cKDTree(out)
                dk, ik = tree.query(out, k=16)
                for s in range(3 * N):
                    other = face[ik[s]] != face[s]
                    if other.any():
                        j = np.argmax(other)
                        nn_d.append(dk[s, j] / TOK_PER_UNIT); nn_is_copy.append(flat[ik[s, j]] == flat[s])
                    cps = np.where((flat == flat[s]) & (face != face[s]))[0]
                    if len(cps):
                        near_copy.append(np.min(np.linalg.norm(out[cps] - out[s], axis=1)) / TOK_PER_UNIT)
        g, er = np.concatenate(gaps), np.concatenate(errs)
        nn_d, nn_is_copy, near_copy_a = np.array(nn_d), np.array(nn_is_copy), np.array(near_copy)
        row = dict(t0=t0, cfg=cfg_scale, shift=shift, gap_med=float(np.median(g)), gap_p90=float(np.percentile(g, 90)),
                   slot_nearest_true_copy_med=float(np.median(near_copy_a)),
                   slot_frac_nearest_true_copy_lt_merge=float((near_copy_a < PAPER_MERGE).mean()),
                   slot_nn_other_face_med=float(np.median(nn_d)),
                   slot_frac_nn_lt_merge=float((nn_d < PAPER_MERGE).mean()),
                   slot_frac_nn_is_true_copy=float(nn_is_copy.mean()),
                   slot_frac_nn_lt_merge_and_true_copy=float(((nn_d < PAPER_MERGE) & nn_is_copy).mean()),
                   frac_gap_lt_1em3=float((g < 1e-3).mean()), frac_gap_lt_paper_merge=float((g < PAPER_MERGE).mean()),
                   frac_gap_lt_2em2=float((g < 2e-2).mean()), vert_err_med=float(np.median(er)),
                   kappa_copy=float(kap_num / kap_den))
        rows.append(row)
        print(f"[C cfg={cfg_scale} shift={shift}] t0={t0:.2f} gap med={row['gap_med']:.4f} p90={row['gap_p90']:.4f} "
              f"<merge={row['frac_gap_lt_paper_merge']:.3f} err med={row['vert_err_med']:.4f} "
              f"kappa={row['kappa_copy']:.3f}", flush=True)
        print(f"    per-slot: nearest true copy med={row['slot_nearest_true_copy_med']:.4f} "
              f"(<merge {row['slot_frac_nearest_true_copy_lt_merge']:.3f}) | NN other-face med="
              f"{row['slot_nn_other_face_med']:.4f} (<merge {row['slot_frac_nn_lt_merge']:.3f}) | "
              f"NN is true copy {row['slot_frac_nn_is_true_copy']:.3f}", flush=True)
    return rows


def exp_B2(model, meshes, ts, targets_per_mesh, delta, token_budget, device, seed=0):
    """Finite-difference, signed version of B at the scale of real copy gaps.
    J[s] = d v_a / d x_s (3x3) by central differences with step `delta` (token units)
    for s in {b* (copy of a in adjacent face i), the two other slots of face i, a itself}."""
    rows = []
    for t in ts:
        recs = []
        rng = np.random.default_rng(seed)
        for mesh in meshes:
            x1, x0, vid = make_sample(mesh, rng)
            N = x1.shape[0]
            _, groups, face = build_pairs(vid, rng)
            flat = vid.reshape(-1)
            cands = []
            for slots in groups.values():
                for a in slots:
                    for b in slots:
                        if face[a] != face[b]:
                            fi = face[b]
                            others = [s for s in range(3 * fi, 3 * fi + 3) if s != b]
                            if all(flat[s] != flat[a] for s in others):
                                cands.append((a, b, others))
            if not cands:
                continue
            sel = rng.choice(len(cands), min(targets_per_mesh, len(cands)), replace=False)
            cands = [cands[i] for i in sel]
            base = torch.from_numpy((t * x1 + (1 - t) * x0).reshape(3 * N, 3)).to(device)
            per_batch = max(1, token_budget // (3 * N) // 24)
            for bstart in range(0, len(cands), per_batch):
                chunk = cands[bstart:bstart + per_batch]
                xs = []
                for (a, b, others) in chunk:
                    for s in [b, others[0], others[1], a]:
                        for c in range(3):
                            for sg in (1.0, -1.0):
                                x = base.clone(); x[s, c] += sg * delta; xs.append(x)
                xb = torch.stack(xs).reshape(len(xs), N, 9)
                with torch.no_grad():
                    v = velocity(model, xb, t, amp=False).reshape(len(chunk), 4, 3, 2, 3 * N, 3)
                for r, (a, b, others) in enumerate(chunk):
                    va = v[r, :, :, :, a, :].cpu().numpy()          # [slot, in c, sign, out c]
                    J = ((va[:, :, 0] - va[:, :, 1]) / (2 * delta)).transpose(0, 2, 1)  # [slot, out, in]
                    recs.append(dict(fro=np.linalg.norm(J, axis=(1, 2)), tr=np.trace(J, axis1=1, axis2=2) / 3))
        fro = np.array([r['fro'] for r in recs]); tr = np.array([r['tr'] for r in recs])
        S = fro[:, 0] / fro[:, 1:3].mean(1)
        row = dict(t=t, delta_tokens=delta, n_targets=len(recs),
                   S_fd_geomean=float(np.exp(np.mean(np.log(S)))), frac_S_fd_gt_2=float((S > 2).mean()),
                   fro_copy_med=float(np.median(fro[:, 0])), fro_other_med=float(np.median(fro[:, 1:3])),
                   fro_self_med=float(np.median(fro[:, 3])),
                   trace_copy_mean=float(tr[:, 0].mean()), trace_copy_med=float(np.median(tr[:, 0])),
                   trace_other_mean=float(tr[:, 1:3].mean()), trace_self_mean=float(tr[:, 3].mean()),
                   ideal_trace_copy=float(1 / (2 * t * (1 - t))),
                   ideal_trace_self=float((1 / (2 * t) - 1) / (1 - t)))
        rows.append(row)
        print(f"[B2 d={delta}] t={t:.2f} S_fd={row['S_fd_geomean']:.2f} (>2: {row['frac_S_fd_gt_2']:.2f}) "
              f"fro copy/other/self={row['fro_copy_med']:.2f}/{row['fro_other_med']:.2f}/{row['fro_self_med']:.2f} | "
              f"tr/3 copy={row['trace_copy_mean']:.2f} other={row['trace_other_mean']:.2f} "
              f"self={row['trace_self_mean']:.2f} | ideal copy={row['ideal_trace_copy']:.2f} "
              f"self={row['ideal_trace_self']:.2f}", flush=True)
    return rows


def exp_E(model, meshes, ts, targets_per_mesh, delta, token_budget, device, seed=0, n_near=10, n_far=10):
    """Influence profile of the trained model (what it does, finite differences, fp32).
    For a target slot a, J = d v_a / d (perturbation), central differences, step `delta` (tokens):
      slot   : move one other-face slot b       -> by clean distance |x1_a - x1_b|
      face   : translate a whole other face i    -> adjacent (holds a copy of a) / nearest non-adjacent / far
      context: translate every face except face(a) together
      self   : move a itself (reference)
    Reports per-group mean trace/3 (signed 'follow' coefficient) and median Frobenius norm."""
    rows, recs = [], []
    for t in ts:
        rng = np.random.default_rng(seed)
        for mesh in meshes:
            x1, x0, vid = make_sample(mesh, rng)
            N = x1.shape[0]
            flat = vid.reshape(-1)
            face = np.repeat(np.arange(N), 3)
            pts = x1.reshape(-1, 3)
            fcent = x1.mean(1)
            base = torch.from_numpy((t * x1 + (1 - t) * x0).reshape(3 * N, 3)).to(device)
            targets = rng.choice(3 * N, min(targets_per_mesh, 3 * N), replace=False)
            for a in targets:
                fa = face[a]
                d_slot = np.linalg.norm(pts - pts[a], axis=1) / TOK_PER_UNIT
                other = face != fa
                copies = np.where(other & (flat == flat[a]))[0]
                noncopy = np.where(other & (flat != flat[a]))[0]
                near = noncopy[np.argsort(d_slot[noncopy])[:n_near]]
                far_pool = noncopy[d_slot[noncopy] > 0.3]
                far = rng.choice(far_pool, min(n_far, len(far_pool)), replace=False) if len(far_pool) else np.array([], int)
                adj_f = np.unique(face[copies])
                d_face = np.linalg.norm(fcent - pts[a], axis=1) / TOK_PER_UNIT
                nonadj = np.setdiff1d(np.arange(N), np.concatenate([adj_f, [fa]]))
                near_f = nonadj[np.argsort(d_face[nonadj])[:n_near]]
                farf_pool = nonadj[d_face[nonadj] > 0.3]
                far_f = rng.choice(farf_pool, min(n_far, len(farf_pool)), replace=False) if len(farf_pool) else np.array([], int)
                # perturbation list: (group, distance, slots to move)
                items = [('self', 0.0, [a])]
                items += [('slot_copy', 0.0, [b]) for b in copies]
                items += [('slot_near', float(d_slot[b]), [b]) for b in near]
                items += [('slot_far', float(d_slot[b]), [b]) for b in far]
                items += [('face_adjacent', float(d_face[f]), list(range(3 * f, 3 * f + 3))) for f in adj_f]
                items += [('face_near', float(d_face[f]), list(range(3 * f, 3 * f + 3))) for f in near_f]
                items += [('face_far', float(d_face[f]), list(range(3 * f, 3 * f + 3))) for f in far_f]
                items.append(('context', 0.0, list(np.where(other)[0])))
                per_batch = max(6, (token_budget // (3 * N)) // 6 * 6)
                pert = [(k, c, sg) for k in range(len(items)) for c in range(3) for sg in (1.0, -1.0)]
                va = np.zeros((len(items), 3, 2, 3))
                for s0 in range(0, len(pert), per_batch):
                    chunk = pert[s0:s0 + per_batch]
                    xs = []
                    for (k, c, sg) in chunk:
                        x = base.clone(); x[items[k][2], c] += sg * delta; xs.append(x)
                    with torch.no_grad():
                        v = velocity(model, torch.stack(xs).reshape(len(xs), N, 9), t, amp=False).reshape(len(xs), 3 * N, 3)
                    vv = v[:, a, :].cpu().numpy()
                    for j, (k, c, sg) in enumerate(chunk):
                        va[k, c, 0 if sg > 0 else 1] = vv[j]
                J = ((va[:, :, 0] - va[:, :, 1]) / (2 * delta)).transpose(0, 2, 1)  # [item, out, in]
                for k, (g, dist, _) in enumerate(items):
                    recs.append(dict(t=t, group=g, dist=dist, trace=float(np.trace(J[k]) / 3),
                                     fro=float(np.linalg.norm(J[k])), n_faces=N))
        sub = [r for r in recs if r['t'] == t]
        for g in ['self', 'slot_copy', 'slot_near', 'slot_far', 'face_adjacent', 'face_near', 'face_far', 'context']:
            rs = [r for r in sub if r['group'] == g]
            if not rs:
                continue
            row = dict(t=t, group=g, n=len(rs), trace_mean=float(np.mean([r['trace'] for r in rs])),
                       trace_se=float(np.std([r['trace'] for r in rs]) / np.sqrt(len(rs))),
                       fro_med=float(np.median([r['fro'] for r in rs])),
                       dist_med=float(np.median([r['dist'] for r in rs])))
            rows.append(row)
            print(f"[E d={delta}] t={t:.2f} {g:14s} n={row['n']:4d} follow(tr/3)={row['trace_mean']:+.4f}"
                  f"±{row['trace_se']:.4f} |J|={row['fro_med']:.4f} dist={row['dist_med']:.3f}", flush=True)
    return rows, recs


def nn_other_face(pts, face):
    tree = cKDTree(pts)
    d, idx = tree.query(pts, k=8)
    out = np.full(len(pts), np.inf)
    for j in range(1, 8):
        ok = (face[idx[:, j]] != face) & np.isinf(out)
        out[ok] = d[ok, j]
    return out


def exp_D(model, meshes, n_samples, amp, device, cfg_scales, seed=0, shift=0.0):
    rows, grid = [], euler_grid(50)
    gt = []
    for mesh in meshes:
        x1, _, _ = make_sample(mesh, np.random.default_rng(seed))
        N = x1.shape[0]
        gt.append(nn_other_face(x1.reshape(-1, 3), np.repeat(np.arange(N), 3)) / TOK_PER_UNIT)
    gt = np.concatenate(gt)
    rows.append(dict(source='ground_truth', nn_med=float(np.median(gt)), nn_p90=float(np.percentile(gt, 90)),
                     frac_lt_1em3=float((gt < 1e-3).mean()), frac_lt_paper_merge=float((gt < PAPER_MERGE).mean()),
                     frac_lt_2em2=float((gt < 2e-2).mean())))
    print(f"[D] GT nn med={rows[-1]['nn_med']:.5f} <1e-3={rows[-1]['frac_lt_1em3']:.3f}", flush=True)
    rng = np.random.default_rng(seed)
    for cfg in cfg_scales:
        nn_all = []
        torch.manual_seed(seed)
        for i in range(n_samples):
            N = meshes[i % len(meshes)]['F'].shape[0]
            z = torch.randn(1, N, 9, device=device)
            out = integrate(model, z, 0.0, amp, cfg, grid, shift)[0].cpu().numpy().reshape(3 * N, 3)
            nn_all.append(nn_other_face(out, np.repeat(np.arange(N), 3)) / TOK_PER_UNIT)
        nn = np.concatenate(nn_all)
        rows.append(dict(source=f'generated_cfg{cfg}', shift=shift, nn_med=float(np.median(nn)), nn_p90=float(np.percentile(nn, 90)),
                         frac_lt_1em3=float((nn < 1e-3).mean()), frac_lt_paper_merge=float((nn < PAPER_MERGE).mean()),
                         frac_lt_2em2=float((nn < 2e-2).mean())))
        print(f"[D] gen cfg={cfg} shift={shift} nn med={rows[-1]['nn_med']:.5f} <1e-3={rows[-1]['frac_lt_1em3']:.3f} "
              f"<merge={rows[-1]['frac_lt_paper_merge']:.3f} <2e-2={rows[-1]['frac_lt_2em2']:.3f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='output/120m-ot-v-bench/checkpoints/last.pt')
    ap.add_argument('--data', default='downloaded_data/shapenet-02828884')
    ap.add_argument('--out', default='output/exp1')
    ap.add_argument('--parts', default='A,B,C,D')
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--jac_max_faces', type=int, default=300)
    ap.add_argument('--jac_meshes', type=int, default=8)
    ap.add_argument('--token_budget', type=int, default=6000)
    ap.add_argument('--gen_samples', type=int, default=16)
    ap.add_argument('--shift', type=float, default=0.0,
                    help='inference time shift for C/D, applied as in inference.py (model gets shift(t), Euler grid unchanged)')
    ap.add_argument('--a_bf16', action='store_true', help='also run part A under bf16 autocast')
    args = ap.parse_args()
    os.chdir(ROOT)
    os.makedirs(args.out, exist_ok=True)
    device = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, cfg = build_model(args.ckpt, device)
    meshes = load_test_meshes(args.data, 800)
    print(f'{len(meshes)} test meshes; faces: min {min(m["F"].shape[0] for m in meshes)} '
          f'max {max(m["F"].shape[0] for m in meshes)}', flush=True)
    seeds = list(range(args.seeds))
    res = dict(ckpt=args.ckpt, n_meshes=len(meshes), train_transport=cfg['transport'])
    parts = args.parts.split(',')
    t0 = time.time()
    ts = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
    if 'A' in parts:
        res['A_fp32'] = exp_A(model, meshes, ts, seeds, False, device)
        if args.a_bf16:
            res['A_bf16'] = exp_A(model, meshes, ts, seeds[:1], True, device)
    if 'B' in parts:
        small = sorted([m for m in meshes if m['F'].shape[0] <= args.jac_max_faces], key=lambda m: m['uid'])
        res['B'] = exp_B(model, small[:args.jac_meshes], [0.5, 0.8, 0.9, 0.95, 0.98], 24, args.token_budget, device)
    if 'B2' in parts:
        small = sorted([m for m in meshes if m['F'].shape[0] <= args.jac_max_faces], key=lambda m: m['uid'])
        res['B2'] = []
        for delta in (0.05, 0.2):
            res['B2'] += exp_B2(model, small[:args.jac_meshes], [0.5, 0.8, 0.9, 0.95, 0.98], 24, delta,
                                args.token_budget * 4, device)
    if 'E' in parts:
        small = sorted([m for m in meshes if m['F'].shape[0] <= args.jac_max_faces], key=lambda m: m['uid'])
        res['E'], res['E_records'] = exp_E(model, small[:args.jac_meshes], [0.5, 0.8, 0.95], 16, 0.1,
                                           args.token_budget * 4, device)
    if 'C' in parts:
        res['C'] = exp_C(model, meshes, [0.5, 0.8, 0.9, 0.95], seeds[:1], True, device, shift=args.shift)
    if 'D' in parts:
        res['D'] = exp_D(model, meshes, args.gen_samples, True, device, [1.0, 2.0], shift=args.shift)
    res['elapsed_s'] = time.time() - t0
    with open(os.path.join(args.out, f'exp1_{"".join(parts)}{f"_shift{args.shift:g}" if args.shift else ""}.json'), 'w') as f:
        json.dump(res, f, indent=1)
    print(f'done in {res["elapsed_s"]:.0f}s')


if __name__ == '__main__':
    main()
