"""
Surface area of a faceted (e.g. Wulff) nanoparticle from its atom positions.

  A_hull : convex hull through the atom centres (the facet planes of the
           surface atoms). It underestimates the area seen by adsorbates.
  A_r    : the same hull expanded outward by the atomic radius r (Minkowski
           sum of the hull and a sphere of radius r: the "atom surface"):
               A_r = A_hull + r * sum_edges(L_e * phi_e) + 4 pi r^2
           with L_e the edge length and phi_e the angle between the normals
           of the two faces sharing the edge (0 for coplanar triangles).
The default r is the Au metallic radius, half the nearest-neighbour distance
(a/(2 sqrt 2) = 0.1442 nm for a = 0.4078 nm). Use A_r for Gamma.

Usage:
    python estimate_np_area.py <gro> [--resname AUNP] [--radius 0.1442] [--value]
    --value: print only A_r (nm^2), for use in scripts
"""
import argparse
import numpy as np
from scipy.spatial import ConvexHull


def particle_area(gro, resname, r):
    """Return (natoms, A_hull, V_hull, A_r) of residue `resname` in a gro file."""
    lines = open(gro).read().splitlines()
    n = int(lines[1])
    x = np.array([[float(l[20:28]), float(l[28:36]), float(l[36:44])]
                  for l in lines[2:2 + n] if l[5:10].strip() == resname])
    if len(x) < 4:
        raise SystemExit(f'{gro}: {len(x)} atoms with residue name {resname}, need >= 4')
    box = np.array(lines[2 + n].split()[:3], dtype=float)
    x = x[0] + (x - x[0] - box * np.round((x - x[0]) / box))     # whole across PBC

    hull = ConvexHull(x)
    normals = hull.equations[:, :3]          # outward unit normal of every triangle
    edges = {}
    for f, tri in enumerate(hull.simplices):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            edges.setdefault((min(a, b), max(a, b)), []).append(f)
    edge_term = 0.0
    for (a, b), faces in edges.items():
        if len(faces) == 2:
            c = np.clip(np.dot(normals[faces[0]], normals[faces[1]]), -1, 1)
            edge_term += np.linalg.norm(x[a] - x[b]) * np.arccos(c)
    A_r = hull.area + r * edge_term + 4 * np.pi * r**2
    return len(x), hull.area, hull.volume, A_r


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('gro')
    p.add_argument('--resname', default='AUNP', help='residue name of the particle (default AUNP)')
    p.add_argument('--radius', type=float, default=0.4078 / (2 * np.sqrt(2)),
                   help='atomic radius r in nm (default: Au, 0.1442)')
    p.add_argument('--value', action='store_true', help='print only A_r')
    a = p.parse_args()
    n, A_hull, V_hull, A_r = particle_area(a.gro, a.resname, a.radius)
    if a.value:
        print(f'{A_r:.2f}')
    else:
        print(f'{n} {a.resname} atoms, r = {a.radius:.4f} nm')
        print(f'A_hull (atom centres)  = {A_hull:8.2f} nm^2   V_hull = {V_hull:.2f} nm^3')
        print(f'A_r    (hull + r)      = {A_r:8.2f} nm^2   '
              f'(sphere of equal area: R = {np.sqrt(A_r / (4 * np.pi)):.3f} nm)')
