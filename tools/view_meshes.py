"""Lay out all .obj files of a folder in a grid and open an interactive 3D viewer (browser).

Usage: uv run python tools/view_meshes.py [folder] [--cols 4]
"""
import argparse
import glob
import math
import os
import webbrowser

import numpy as np
import trimesh
import trimesh.viewer

parser = argparse.ArgumentParser()
parser.add_argument("folder", nargs="?", default="output/single-gpu-bench/infer_last")
parser.add_argument("--cols", type=int, default=4)
args = parser.parse_args()

files = sorted(glob.glob(os.path.join(args.folder, "*.obj")))
if not files:
    raise SystemExit(f"No .obj files in {args.folder}")

scene = trimesh.Scene()
cols = args.cols
for i, f in enumerate(files):
    mesh = trimesh.load(f, force="mesh", process=False)
    mesh.apply_translation(-mesh.bounds.mean(axis=0))
    mesh.apply_scale(1.0 / max(mesh.extents.max(), 1e-8))
    row, col = divmod(i, cols)
    mesh.apply_translation([col * 1.3, 0, row * 1.3])  # grid on the ground plane (y up)
    rng = np.random.default_rng(i)
    mesh.visual.face_colors = np.append(rng.integers(80, 230, 3), 255)
    scene.add_geometry(mesh, node_name=os.path.basename(f))
    print(f"{os.path.basename(f)}: {len(mesh.faces)} faces")

out = os.path.join(args.folder, "viewer.html")
with open(out, "w", encoding="utf-8") as fh:
    fh.write(trimesh.viewer.scene_to_html(scene))
print(f"Wrote {out}")
webbrowser.open("file://" + os.path.abspath(out))
