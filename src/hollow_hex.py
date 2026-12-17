#!/usr/bin/env python3
"""
hollow_hex: hollow STL models for SLA printing with a vertical honeycomb infill

The model keeps the orientation it has in the file. The flat bottom face (lowest
Z) is opened, the inside is hollowed to the given wall thickness, and a
honeycomb of vertical hexagonal channels, open at the bottom, is left inside.
The outer mesh is not resampled (only the bottom plane changes, since it gets
the openings).

Examples:
    python hollow_hex.py part.stl
    python hollow_hex.py part.stl -o part_hollow.stl --wall 4 --cell 24 --rib 2.5
    python hollow_hex.py part.stl --no-honeycomb

Dependencies: numpy, scipy, scikit-image

Copyright (c) 2026 Rare Kolesar. MIT License.
"""

import argparse
import struct
import sys
import time
from collections import deque

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree, Delaunay
from skimage.measure import marching_cubes

SQRT3 = np.sqrt(3.0)
SNAP = 0.05
LAST_RESULT = None  # (V, F, tags, vol0, vol1), tags: 0 outside, 1 ribs, 2 bottom, 3 inner ceiling, 4 holes



# ----------------------------------------------------------------------------
# STL input and output
# ----------------------------------------------------------------------------

def read_stl_attr(path):
    """Return the attribute of every triangle in a binary STL (or None)."""
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + n * 50 == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([
                ("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                count=n, offset=84)
            return rec["a"].copy()
    return None


def read_stl(path):
    with open(path, "rb") as fh:
        data = fh.read()
    if len(data) >= 84:
        n = struct.unpack("<I", data[80:84])[0]
        if 84 + n * 50 == len(data):
            rec = np.frombuffer(data, dtype=np.dtype([
                ("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]),
                count=n, offset=84)
            return rec["v"].astype(np.float64)
    # ASCII
    txt = data.decode("latin-1").split()
    vals = []
    for i, tok in enumerate(txt):
        if tok == "vertex":
            vals.append((float(txt[i + 1]), float(txt[i + 2]), float(txt[i + 3])))
    if not vals or len(vals) % 3:
        raise ValueError("Not a valid STL file")
    return np.asarray(vals, dtype=np.float64).reshape(-1, 3, 3)


def write_stl(path, verts, faces, attr=None, header=b"hollow_hex"):
    tri = verts[faces].astype(np.float32)
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(nrm, axis=1, keepdims=True)
    nrm = np.where(ln > 0, nrm / np.maximum(ln, 1e-30), 0).astype(np.float32)
    rec = np.zeros(len(faces), dtype=np.dtype([
        ("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    rec["n"] = nrm
    rec["v"] = tri
    if attr is not None:
        rec["a"] = attr
    with open(path, "wb") as fh:
        head = header[:80].ljust(80, b" ")
        fh.write(head)
        fh.write(struct.pack("<I", len(faces)))
        fh.write(rec.tobytes())


def weld(tris):
    flat = tris.reshape(-1, 3)
    verts, inv = np.unique(flat, axis=0, return_inverse=True)
    faces = inv.reshape(-1, 3)
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    return verts, faces[ok]


# ----------------------------------------------------------------------------
# Mesh checks
# ----------------------------------------------------------------------------

def edge_report(faces):
    """Return (number of unpaired edges, number of duplicated directed edges)."""
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    n = int(faces.max()) + 1
    key = e[:, 0].astype(np.int64) * n + e[:, 1]
    rkey = e[:, 1].astype(np.int64) * n + e[:, 0]
    ks = np.sort(key)
    dup = int(np.count_nonzero(ks[1:] == ks[:-1]))
    has_rev = np.isin(key, rkey)
    return int(np.count_nonzero(~has_rev)), dup


def signed_volume(verts, faces):
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


# ----------------------------------------------------------------------------
# Careful automatic mesh repair
# ----------------------------------------------------------------------------

def _find(parent, i):
    root = i
    while parent[root] != root:
        root = parent[root]
    while parent[i] != root:
        parent[i], i = root, parent[i]
    return root


def _edge_maps(faces):
    """directed edge -> list of faces"""
    d = {}
    for fi, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            d.setdefault((u, v), []).append(fi)
    return d


def repair_mesh(verts, faces, tol, max_hole, log):
    """Repair only what is safe. Return (verts, faces, components, report)."""
    rep = []
    # 1. merge vertices that almost coincide (cracks from CAD export)
    pairs = cKDTree(verts).query_pairs(tol, output_type="ndarray")
    if len(pairs):
        parent = list(range(len(verts)))
        for a, b in pairs:
            ra, rb = _find(parent, a), _find(parent, b)
            if ra != rb:
                parent[rb] = ra
        root = np.array([_find(parent, i) for i in range(len(verts))])
        uniq, inv = np.unique(root, return_inverse=True)
        verts = verts[uniq]
        faces = inv[faces]
        rep.append(f"merged {len(root) - len(uniq)} vertices closer than {tol} mm")
    # 2. triangles with a repeated vertex
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    if (~ok).sum():
        rep.append(f"removed {int((~ok).sum())} triangles with a repeated vertex")
    faces = faces[ok]
    # 3. duplicate triangles: same direction keeps one, opposite (double wall) removes both
    key = np.sort(faces, axis=1)
    _, first, inv, cnt = np.unique(key, axis=0, return_index=True, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    if (cnt > 1).any():
        keepf = np.zeros(len(faces), dtype=bool)
        keepf[first] = True
        ndup = 0
        for g in np.nonzero(cnt > 1)[0]:
            members = np.nonzero(inv == g)[0]
            ref = faces[members[0]]
            same = []
            opp = []
            for mi in members:
                f = faces[mi]
                r = np.roll(f, -int(np.nonzero(f == ref[0])[0][0]))
                (same if r[1] == ref[1] else opp).append(mi)
            keepf[members] = False
            ns, no = len(same), len(opp)
            # opposite pairs cancel out, extra copies in the same direction are dropped
            if ns > no:
                keepf[same[0]] = True
            elif no > ns:
                keepf[opp[0]] = True
            ndup += len(members) - int(keepf[members].sum())
        faces = faces[keepf]
        rep.append(f"removed {ndup} duplicate triangles")
    # 4. consistent winding within each component (BFS over edges with exactly two faces)
    em = _edge_maps(faces)
    und = {}
    for (u, v), fl in em.items():
        k = (u, v) if u < v else (v, u)
        und.setdefault(k, []).extend(fl)
    adj = [[] for _ in range(len(faces))]
    for k, fl in und.items():
        if len(fl) == 2:
            adj[fl[0]].append((fl[1], k))
            adj[fl[1]].append((fl[0], k))
    flip = np.zeros(len(faces), dtype=bool)
    seen = np.zeros(len(faces), dtype=bool)
    comp = np.full(len(faces), -1)
    ncomp = 0
    nflip = 0

    def has_dir(fi, u, v):
        a, b, c = faces[fi]
        if flip[fi]:
            a, b, c = a, c, b
        return (a, b) == (u, v) or (b, c) == (u, v) or (c, a) == (u, v)

    for s0 in range(len(faces)):
        if seen[s0]:
            continue
        seen[s0] = True
        comp[s0] = ncomp
        dq = deque([s0])
        members = [s0]
        while dq:
            fi = dq.popleft()
            for fj, (u, v) in adj[fi]:
                if seen[fj]:
                    continue
                seen[fj] = True
                comp[fj] = ncomp
                # fi and fj must use the shared edge in opposite directions
                if has_dir(fi, u, v) == has_dir(fj, u, v):
                    flip[fj] = True
                dq.append(fj)
                members.append(fj)
        # keep the winding most faces had in the original
        m = np.array(members)
        if flip[m].sum() * 2 > len(m):
            flip[m] = ~flip[m]
        ncomp += 1
    if flip.any():
        faces[flip] = faces[flip][:, ::-1]
        nflip = int(flip.sum())
        rep.append(f"flipped {nflip} triangles with wrong winding")
    # 5. fill small holes
    em = _edge_maps(faces)
    bnd = [(u, v) for (u, v) in em if (v, u) not in em and len(em[(u, v)]) == 1]
    if bnd:
        out = {}
        for u, v in bnd:
            out.setdefault(u, []).append(v)
        new_f = []
        new_v = []
        filled = skipped = 0
        for u0 in list(out):
            while out.get(u0):
                loop = [u0]
                u = u0
                okl = True
                while True:
                    lst = out.get(u)
                    if not lst:
                        okl = False
                        break
                    v = lst.pop()
                    if v == u0:
                        break
                    loop.append(v)
                    u = v
                    if len(loop) > max_hole:
                        okl = False
                        break
                if not okl or len(loop) < 3:
                    skipped += 1
                    continue
                if len(loop) == 3:
                    a_, b_, c_ = loop
                    new_f.append([c_, b_, a_])
                else:
                    cidx = len(verts) + len(new_v)
                    new_v.append(verts[loop].mean(0))
                    for i in range(len(loop)):
                        p, q = loop[i], loop[(i + 1) % len(loop)]
                        new_f.append([q, p, cidx])
                filled += 1
        if new_v:
            verts = np.vstack([verts, np.array(new_v)])
        if new_f:
            faces = np.vstack([faces, np.array(new_f, dtype=faces.dtype)])
        if filled:
            rep.append(f"filled {filled} holes (up to {max_hole} edges)")
        if skipped:
            rep.append(f"NOT filled: {skipped} holes (too large or complex)")
    return verts, faces, comp, rep


# ----------------------------------------------------------------------------
# Inside or outside: counting crossings of vertical rays
# ----------------------------------------------------------------------------

def occupancy(tri, xs, ys, zs):
    nx, ny, nz = len(xs), len(ys), len(zs)
    occ = np.zeros((nx, ny, nz), dtype=bool)
    x0, h = xs[0], xs[1] - xs[0]
    z0 = zs[0]
    ty = tri[:, :, 1]
    tymin, tymax = ty.min(1), ty.max(1)
    for j, yj in enumerate(ys):
        sel = np.nonzero((tymin < yj) & (tymax > yj))[0]
        if len(sel) == 0:
            continue
        T = tri[sel]
        s = T[:, :, 1] > yj
        lone = np.where(s[:, 0] == s[:, 1], 2, np.where(s[:, 0] == s[:, 2], 1, 0))
        idx = np.arange(len(T))
        P = T[idx, lone]
        Q = T[idx, (lone + 1) % 3]
        R = T[idx, (lone + 2) % 3]
        t1 = (yj - P[:, 1]) / (Q[:, 1] - P[:, 1])
        t2 = (yj - P[:, 1]) / (R[:, 1] - P[:, 1])
        A = P + (Q - P) * t1[:, None]
        B = P + (R - P) * t2[:, None]
        xa, za, xb, zb = A[:, 0], A[:, 2], B[:, 0], B[:, 2]
        lo = np.minimum(xa, xb)
        hi = np.maximum(xa, xb)
        i0 = np.ceil((lo - x0) / h).astype(np.int64)
        i1 = np.ceil((hi - x0) / h).astype(np.int64)
        i0 = np.clip(i0, 0, nx)
        i1 = np.clip(i1, 0, nx)
        cnt = i1 - i0
        m = cnt > 0
        if not m.any():
            continue
        cnt = cnt[m]
        rep = np.repeat(np.arange(m.sum()), cnt)
        start = np.repeat(i0[m], cnt)
        off = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
        ii = start + off
        xa_, za_, xb_, zb_ = xa[m][rep], za[m][rep], xb[m][rep], zb[m][rep]
        dx = xb_ - xa_
        dx = np.where(np.abs(dx) < 1e-300, 1e-300, dx)
        zhit = za_ + (xs[ii] - xa_) * (zb_ - za_) / dx
        k = np.ceil((zhit - z0) / h).astype(np.int64)
        k = np.clip(k, 0, nz)
        hist = np.bincount(ii * (nz + 1) + k, minlength=nx * (nz + 1)).reshape(nx, nz + 1)
        occ[:, j, :] = (np.cumsum(hist, axis=1)[:, :nz] % 2) == 1
    return occ


# ----------------------------------------------------------------------------
# Exact point to triangle distance (after Ericson, Real-Time Collision Detection)
# ----------------------------------------------------------------------------

def point_tri_dist(p, a, b, c):
    ab, ac = b - a, c - a
    ap, bp, cp = p - a, p - b, p - c
    d1 = np.einsum("ij,ij->i", ab, ap)
    d2 = np.einsum("ij,ij->i", ac, ap)
    d3 = np.einsum("ij,ij->i", ab, bp)
    d4 = np.einsum("ij,ij->i", ac, bp)
    d5 = np.einsum("ij,ij->i", ab, cp)
    d6 = np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2

    def sdiv(n, d):
        return n / np.where(np.abs(d) < 1e-300, 1e-300, d)

    den = va + vb + vc
    v = sdiv(vb, den)
    w = sdiv(vc, den)
    res = a + ab * v[:, None] + ac * w[:, None]
    m = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    ww = sdiv(d4 - d3, (d4 - d3) + (d5 - d6))
    res[m] = (b + (c - b) * ww[:, None])[m]
    m = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    ww = sdiv(d2, d2 - d6)
    res[m] = (a + ac * ww[:, None])[m]
    m = (d6 >= 0) & (d5 <= d6)
    res[m] = c[m]
    m = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    vv = sdiv(d1, d1 - d3)
    res[m] = (a + ab * vv[:, None])[m]
    m = (d3 >= 0) & (d4 <= d3)
    res[m] = b[m]
    m = (d1 <= 0) & (d2 <= 0)
    res[m] = a[m]
    return np.linalg.norm(p - res, axis=1)


def sample_triangles(tri, spacing):
    """Dense samples over triangles, return (points, triangle index)."""
    e = np.stack([np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1),
                  np.linalg.norm(tri[:, 2] - tri[:, 1], axis=1),
                  np.linalg.norm(tri[:, 0] - tri[:, 2], axis=1)], 1).max(1)
    ns = np.clip(np.ceil(e / spacing).astype(int), 1, 400)
    pts, ids = [], []
    for n in np.unique(ns):
        sel = np.nonzero(ns == n)[0]
        i, j = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        keep = (i + j) <= n
        u = (i[keep] / n).astype(np.float64)
        v = (j[keep] / n).astype(np.float64)
        wa = 1 - u - v
        T = tri[sel]
        P = (wa[None, :, None] * T[:, None, 0] + u[None, :, None] * T[:, None, 1]
             + v[None, :, None] * T[:, None, 2])
        pts.append(P.reshape(-1, 3))
        ids.append(np.repeat(sel, len(u)))
    return np.concatenate(pts), np.concatenate(ids)


# ----------------------------------------------------------------------------
# Honeycomb
# ----------------------------------------------------------------------------

def hex_field(X, Y, cell, rib, hole_sides=0):
    """Return (channel field, t2 for holes, wall midpoints mx, my). The field is
    positive inside channels and negative in ribs. t2 is the squared distance to
    the vertical plane through the hole axis in the nearest wall, inf if no hole."""
    s = cell
    r = Y / (s * SQRT3 / 2)
    q = X / s - r / 2
    cx, cy, cz = q, -q - r, r
    rx, ry, rz = np.round(cx), np.round(cy), np.round(cz)
    dx, dy, dz = np.abs(rx - cx), np.abs(ry - cy), np.abs(rz - cz)
    fx = (dx > dy) & (dx > dz)
    fy = ~fx & (dy > dz)
    fz = ~fx & ~fy
    rx = np.where(fx, -ry - rz, rx)
    ry = np.where(fy, -rx - rz, ry)
    rz = np.where(fz, -rx - ry, rz)
    ccx = rx * s + rz * s / 2
    ccy = rz * s * SQRT3 / 2
    ux, uy = X - ccx, Y - ccy
    # projections on the 6 side normals (0, 60, ... 300 degrees)
    ang = np.arange(6) * np.pi / 3
    proj = np.stack([ux * np.cos(a) + uy * np.sin(a) for a in ang])
    hn = proj.max(0)
    field = (s / 2 - hn) - rib / 2
    if not hole_sides:
        return field, None, None, None
    k = proj.argmax(0)
    mx = ccx + s / 2 * np.cos(ang[k])
    my = ccy + s / 2 * np.sin(ang[k])
    # tangent of side k
    t = -ux * np.sin(ang[k]) + uy * np.cos(ang[k])
    if hole_sides == 6:
        holed = np.ones_like(k, dtype=bool)
    elif hole_sides == 2:
        # each cell drills its sides at 0 and 60 degrees; the neighbour sees the same
        # wall as 180 and 240, so no wall is drilled twice
        holed = (k == 0) | (k == 3) | (k == 1) | (k == 4)
    else:
        # exactly 3 holes per cell: both sides at 0 and 180 degrees, plus
        # 60 degrees in even rows or 240 in odd rows (same wall from both sides)
        even = (np.mod(rz, 2) == 0)
        holed = (k == 0) | (k == 3) | ((k == 1) & even) | ((k == 4) & ~even)
    t2 = np.where(holed, t * t, np.inf)
    return field, t2, mx, my


# ----------------------------------------------------------------------------
# Triangulation of the bottom plane with openings (conforming Delaunay)
# ----------------------------------------------------------------------------

def triangulate_bottom(verts, faces, zmin, log, tags=None):
    """faces: list of [a,b,c] without the bottom plane. Fill the bottom so that
    every free edge gets a pair. Modifies verts (list) and faces (list)."""
    # free directed edges -> face
    bnd = {}
    for fi, (a, b, c) in enumerate(faces):
        for u, v in ((a, b), (b, c), (c, a)):
            if (v, u) in bnd:
                del bnd[(v, u)]
            else:
                bnd[(u, v)] = fi
    if not bnd:
        return []

    def split_edge(u, v):
        fi = bnd.pop((u, v))
        a, b, c = faces[fi]
        # rotate so that (u,v) is the first edge
        if (a, b) == (u, v):
            w = c
        elif (b, c) == (u, v):
            w = a
        else:
            w = b
        m = len(verts)
        pu, pv = verts[u], verts[v]
        verts.append(((pu[0] + pv[0]) / 2, (pu[1] + pv[1]) / 2, (pu[2] + pv[2]) / 2))
        faces[fi] = [u, m, w]
        faces.append([m, v, w])
        if tags is not None:
            tags.append(tags[fi])
        bnd[(u, m)] = fi
        bnd[(m, v)] = len(faces) - 1

    n_start = len(bnd)
    for it in range(200):
        if len(bnd) > 20 * n_start + 1000:
            raise RuntimeError("bottom plane edges intersect, assembly bodies probably overlap at the bottom")
        edges = list(bnd.keys())
        vid = sorted({x for e in edges for x in e})
        pos = {g: i for i, g in enumerate(vid)}
        xy = np.array([[verts[g][0], verts[g][1]] for g in vid])
        dt = Delaunay(xy)
        simp = dt.simplices
        present = set()
        for s in simp:
            a, b, c = s
            present.add((min(a, b), max(a, b)))
            present.add((min(b, c), max(b, c)))
            present.add((min(a, c), max(a, c)))
        missing = []
        for (u, v) in edges:
            pu, pv = pos[u], pos[v]
            if (min(pu, pv), max(pu, pv)) not in present:
                missing.append((u, v))
        if not missing:
            break
        for (u, v) in missing:
            split_edge(u, v)
    else:
        raise RuntimeError("bottom triangulation did not converge")
    if it:
        log(f"  bottom: {it} rounds of edge refinement")

    # crossing parity over constrained edges, BFS from the hull
    cons = set()
    for (u, v) in bnd:
        pu, pv = pos[u], pos[v]
        cons.add((min(pu, pv), max(pu, pv)))
    nb = dt.neighbors
    ntri = len(simp)
    par = np.full(ntri, -1, dtype=np.int8)
    dq = deque()

    def edge_opp(s, k):
        i, j = s[(k + 1) % 3], s[(k + 2) % 3]
        return (min(i, j), max(i, j))

    for t in range(ntri):
        for k in range(3):
            if nb[t, k] == -1 and par[t] == -1:
                par[t] = 1 if edge_opp(simp[t], k) in cons else 0
                dq.append(t)
    while dq:
        t = dq.popleft()
        for k in range(3):
            o = nb[t, k]
            if o == -1 or par[o] != -1:
                continue
            flip = edge_opp(simp[t], k) in cons
            par[o] = par[t] ^ (1 if flip else 0)
            dq.append(o)
    out = []
    for t in np.nonzero(par == 1)[0]:
        a, b, c = (vid[i] for i in simp[t])
        pa, pb, pc = verts[a], verts[b], verts[c]
        cr = (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0])
        out.append([a, c, b] if cr > 0 else [a, b, c])  # normal points down
    return out


# ----------------------------------------------------------------------------
# Main pipeline
# ----------------------------------------------------------------------------

def hollow(args):
    t0 = time.time()

    def log(msg):
        print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)

    tris = read_stl(args.input)
    verts, faces = weld(tris)
    open_e, dup_e = edge_report(faces)
    log(f"loaded {len(faces)} triangles, {len(verts)} vertices")
    if (open_e or dup_e) and args.repair:
        log(f"mesh is not closed (open edges {open_e}, duplicated {dup_e}), repairing:")
        verts, faces, _, rep = repair_mesh(verts, faces, args.repair_tol, args.max_hole, log)
        for r in rep:
            log("  " + r)
        open_e, dup_e = edge_report(faces)
        if open_e == 0 and dup_e == 0:
            log("  mesh is now closed")
    if open_e or dup_e:
        sys.exit(f"ERROR: mesh is not closed (open edges {open_e}, "
                 f"duplicated {dup_e}). Repair the model and try again.")
    vol0 = signed_volume(verts, faces)
    if vol0 < 0:
        faces = faces[:, ::-1].copy()
        vol0 = -vol0
        log("normals were inverted, fixed")

    zmin = verts[:, 2].min()
    tri = verts[faces]
    nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(nrm, axis=1)
    bottom = (tri[:, :, 2].max(1) <= zmin + args.tol) & (nrm[:, 2] < -0.999 * np.maximum(ln, 1e-30))
    if not bottom.any():
        sys.exit("ERROR: no flat bottom face at the lowest Z point.")
    area_b = 0.5 * ln[bottom].sum()
    log(f"bottom plane: {bottom.sum()} triangles, {area_b:.1f} mm2, Z = {zmin:.3f}")

    side_idx = np.nonzero(~bottom)[0]
    side_tri = tri[side_idx]

    # --- voxel grid ---
    h = args.voxel
    lo = verts.min(0)
    hi = verts.max(0)
    pad = 2
    jit = np.array([0.3183098861837907, 0.2718281828459045]) * h * 1e-3
    xs = lo[0] - pad * h + jit[0] + np.arange(int(np.ceil((hi[0] - lo[0]) / h)) + 2 * pad + 1) * h
    ys = lo[1] - pad * h + jit[1] + np.arange(int(np.ceil((hi[1] - lo[1]) / h)) + 2 * pad + 1) * h
    # layer 0 is below the bottom (z = zmin - h/2), layer 1 above it (zmin + h/2)
    nz = int(np.ceil((hi[2] - zmin) / h)) + pad + 1
    zs = zmin - h / 2 + np.arange(nz) * h
    nx, ny = len(xs), len(ys)
    log(f"grid {nx} x {ny} x {nz} voxels, step {h} mm")

    # each closed component separately, then union: overlapping bodies in
    # assemblies must not cancel the inside (inner cavities are subtracted)
    from scipy.sparse import coo_matrix as _coo
    from scipy.sparse.csgraph import connected_components as _cc
    nv = len(verts)
    g = _coo((np.ones(3 * len(faces)), (np.repeat(faces[:, 0], 3), faces[:, [0, 1, 2]].ravel())),
             shape=(nv, nv))
    ncomp_b, vlab = _cc(g, directed=False)
    flab = vlab[faces[:, 0]]
    if ncomp_b > 1:
        occ = np.zeros((len(xs), len(ys), len(zs)), dtype=bool)
        npos = nneg = 0
        for c in np.unique(flab):
            fc = faces[flab == c]
            if signed_volume(verts, fc) >= 0:
                occ |= occupancy(verts[fc], xs, ys, zs)
                npos += 1
            else:
                occ &= ~occupancy(verts[fc], xs, ys, zs)
                nneg += 1
        log(f"model has {npos} bodies" + (f" and {nneg} inner cavities" if nneg else ""))
    else:
        occ = occupancy(tri, xs, ys, zs)
    occ[:, :, 0] = occ[:, :, 1]
    log("inside determined")

    # --- distance to walls (without the bottom plane) ---
    # coarse EDT extended downwards, so the bottom does not count as a wall
    ext = int(np.ceil((args.wall + 4 * h) / h)) + 1
    occ_ext = np.concatenate([np.repeat(occ[:, :, 1:2], ext, axis=2), occ[:, :, 1:]], axis=2)
    edt = ndimage.distance_transform_edt(occ_ext, sampling=h)[:, :, ext:]
    del occ_ext
    dist = np.zeros((nx, ny, nz - 1), dtype=np.float32)
    dist[:] = edt
    del edt

    # --- honeycomb and holes (hole height is measured from the ceiling of each column) ---
    hr = args.hole / 2
    hs = args.hole_sides if (args.honeycomb and args.hole > 0) else 0
    if args.honeycomb:
        X, Y = np.meshgrid(xs - (lo[0] + hi[0]) / 2, ys - (lo[1] + hi[1]) / 2, indexing="ij")
        ca, sa = np.cos(np.radians(args.cell_angle)), np.sin(np.radians(args.cell_angle))
        # honeycomb rotated about the vertical: when tilted about Y no channel wall
        # is perpendicular to the tilt direction, so channels are self supporting
        fh, t2, mx, my = hex_field(ca * X + sa * Y, -sa * X + ca * Y, args.cell, args.rib, hs)
        if mx is not None:
            mx, my = ca * mx - sa * my, sa * mx + ca * my
        fh = fh.astype(np.float32)
    # layers used for the inner surface: dense near the bottom, and above that
    # evenly spaced (honeycomb walls are vertical). With holes the step is
    # at most the hole radius and hole centres fall exactly on those layers,
    # so a hole becomes a rhombus without any extra layers.
    step = args.zstep if not hs else min(args.zstep, hr)
    m = max(1, int(round(step / h)))
    keep = set(range(min(3, nz))) | set(range(1, nz, m)) | {nz - 2, nz - 1}
    keep = np.array(sorted(k for k in keep if 0 <= k < nz))
    keep_mask = np.zeros(nz, dtype=bool)
    keep_mask[keep] = True
    log(f"surface uses {len(keep)} of {nz} layers")
    zc = None
    if hs:
        if args.hole_z is not None:
            zc = np.full((nx, ny), zmin + args.hole_z)
        else:
            # ceiling: top of the first cavity above the bottom in each column (coarse EDT is enough)
            fa = np.where(occ[:, :, 1:], dist - args.wall, -h)
            pos = fa > 0
            L = pos.shape[2]
            has = pos.any(2)
            first = pos.argmax(2)
            after = np.arange(L)[None, None, :] >= first[:, :, None]
            end = (~pos & after).argmax(2)
            end = np.where(end == 0, L - 1, end)
            kt = np.clip(end - 1, 0, L - 2)
            f0 = np.take_along_axis(fa, kt[:, :, None], 2)[:, :, 0]
            f1 = np.take_along_axis(fa, (kt + 1)[:, :, None], 2)[:, :, 0]
            frac = np.clip(f0 / np.where(f0 - f1 > 1e-9, f0 - f1, 1e-9), 0, 1)
            ceil = zs[1:][kt] + frac * h
            ceil = np.where(has, ceil, np.nan)
            del fa, pos, after
            # ceiling at the middle of the wall, then the hole centre
            ci = (mx + (lo[0] + hi[0]) / 2 - xs[0]) / h
            cj = (my + (lo[1] + hi[1]) / 2 - ys[0]) / h
            ceil0 = np.nan_to_num(ceil, nan=-1e9)
            cm = ndimage.map_coordinates(ceil0, [ci, cj], order=1, mode="nearest")
            # highest layer whose hole does not touch the ceiling (top edge at least hole_top
            # below it), and the hole must not be further than hole_max from the ceiling
            Zk = zs[keep]
            target = cm - args.hole_top - hr
            idx = np.searchsorted(Zk, target, side="right") - 1
            zc = Zk[np.clip(idx, 0, len(Zk) - 1)]
            ok = (idx >= 0) & (cm > zmin) & (zc + hr >= cm - args.hole_max)
            zc = np.where(ok, zc, np.nan)
        t2 = np.where(np.isfinite(zc), t2, np.inf)
        zc = np.nan_to_num(zc, nan=zmin)

    # exact values are needed only around the level d = wall
    band = occ[:, :, 1:] & (np.abs(dist - args.wall) <= 2 * h) & keep_mask[None, None, 1:]
    bi = np.nonzero(band)
    log(f"exact distance for {len(bi[0]):,} voxels near the wall")
    samp, sid = sample_triangles(side_tri, h)
    q = np.round(samp / (h * 0.25)).astype(np.int64)
    _, u = np.unique(q, axis=0, return_index=True)
    samp, sid = samp[u], sid[u]
    tree = cKDTree(samp)
    P = np.stack([xs[bi[0]], ys[bi[1]], zs[1:][bi[2]]], 1)
    K = 8
    exact = np.empty(len(P))
    CH = 200000
    for s0 in range(0, len(P), CH):
        p = P[s0:s0 + CH]
        _, nn = tree.query(p, k=K, workers=-1)
        cand = sid[nn]
        best = np.full(len(p), np.inf)
        for k in range(K):
            T = side_tri[cand[:, k]]
            d = point_tri_dist(p, T[:, 0], T[:, 1], T[:, 2])
            best = np.minimum(best, d)
        exact[s0:s0 + CH] = best
    dist[bi] = exact
    del tree, samp, sid
    log("distance computed")

    f = np.full((nx, ny, nz), -h, dtype=np.float32)
    inside = occ[:, :, 1:]
    # outside the model the field keeps falling with distance. A constant value here
    # would pull the ceiling up between sparse layers and make the wall too thin
    outside = ndimage.distance_transform_edt(~inside, sampling=h).astype(np.float32)
    fs = np.where(inside, dist - args.wall, -args.wall - outside)
    del outside
    if args.honeycomb:
        comb = np.repeat(fh[:, :, None], nz - 1, axis=2)
        if hs:
            for j in np.nonzero(keep_mask[1:])[0]:
                dz = zs[1 + j] - zc
                fo = hr - np.sqrt(t2 + dz * dz)
                comb[:, :, j] = np.maximum(comb[:, :, j], fo)
        fs = np.minimum(fs, comb)
        del comb
    f[:, :, 1:] = fs
    f[:, :, 0] = f[:, :, 1]
    # values close to zero create micro triangles that slicers report as
    # errors, so push them away from zero (surface moves at most SNAP * voxel)
    snap = SNAP * h
    near = np.abs(f) < snap
    f[near] = np.where(f[near] >= 0, snap, -snap)
    # close the grid borders (except the bottom)
    f[0, :, :] = f[-1, :, :] = -h
    f[:, 0, :] = f[:, -1, :] = -h
    f[:, :, -1] = -h
    del dist, fs, occ
    if (f > 0).sum() == 0:
        sys.exit("ERROR: model is too thin for this wall thickness, nothing to hollow.")

    f = f[:, :, keep]
    mv, mf, _, _ = marching_cubes(f, level=0.0, allow_degenerate=False)
    mv = mv.astype(np.float64)
    mv[:, 0] = xs[0] + mv[:, 0] * h
    mv[:, 1] = ys[0] + mv[:, 1] * h
    mv[:, 2] = np.interp(mv[:, 2], np.arange(len(keep)), zs[keep])
    del f
    below = mv[:, 2] < zmin
    mv[below, 2] = zmin
    flat = below[mf].all(1)
    mf = mf[~flat]
    log(f"inner surface: {len(mf)} triangles")

    # trapped cavities (components that do not reach the bottom) are removed
    nmv = len(mv)
    ea = np.concatenate([mf[:, 0], mf[:, 1]])
    eb = np.concatenate([mf[:, 1], mf[:, 2]])
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    g = coo_matrix((np.ones(len(ea)), (ea, eb)), shape=(nmv, nmv))
    ncomp, lab = connected_components(g, directed=False)
    touch = np.zeros(ncomp, dtype=bool)
    touch[lab[below]] = True
    keep = touch[lab[mf[:, 0]]]
    closed = len(np.unique(lab[mf[~keep, 0]]))
    if (~keep).any():
        log(f"WARNING: {int(closed)} closed cavities not connected to the bottom stay solid")
    mf = mf[keep]

    # orientation of the inner surface: skimage already returns normals towards the
    # cavity for this convention (cavity is f > 0), no flipping needed

    # merge with the original
    used = np.unique(mf)
    remap = np.full(nmv, -1, dtype=np.int64)
    remap[used] = np.arange(len(used)) + len(verts)
    all_v = [tuple(v) for v in verts] + [tuple(v) for v in mv[used]]
    all_f = faces[~bottom].tolist() + remap[mf].tolist()
    # inner surfaces: 1 honeycomb ribs, 3 inner side of the outer wall (ceiling)
    inner_tag = np.full(len(mf), 3, dtype=np.int64)
    if args.honeycomb:
        cc = mv[mf].mean(1)
        Xc = cc[:, 0] - (lo[0] + hi[0]) / 2
        Yc = cc[:, 1] - (lo[1] + hi[1]) / 2
        fhc, _, _, _ = hex_field(ca * Xc + sa * Yc, -sa * Xc + ca * Yc, args.cell, args.rib, 0)
        tv = mv[mf]
        nzc = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        nzc = np.abs(nzc[:, 2]) / np.maximum(np.linalg.norm(nzc, axis=1), 1e-30)
        near_rib = fhc <= 0.5 * h
        # upright rib walls; sloped parts where rib meets ceiling stay ceiling
        inner_tag[near_rib & (nzc <= 0.3)] = 1
        # surfaces of holes through ribs (within rib thickness)
        inner_tag[fhc < -0.3] = 4
    tags = [0] * int((~bottom).sum()) + inner_tag.tolist()
    try:
        bot = triangulate_bottom(all_v, all_f, zmin, log, tags)
    except RuntimeError as e:
        sys.exit(f"ERROR: {e}. Union the bodies and try again.")
    all_f += bot
    tags += [2] * len(bot)
    V = np.asarray(all_v)
    F = np.asarray(all_f, dtype=np.int64)
    log(f"bottom plane with openings: {len(bot)} triangles")

    open_e, dup_e = edge_report(F)
    vol1 = signed_volume(V, F)
    if vol1 > vol0 or vol1 <= 0:
        # orientation safety check
        sys.exit("ERROR: inner surface orientation is not consistent.")
    global LAST_RESULT
    LAST_RESULT = (V, F, np.asarray(tags, dtype=np.int8), vol0, vol1)
    # surface tags go into the triangle attribute so other tools can use them
    write_stl(args.output, V, F, attr=np.asarray(tags, dtype=np.uint16))
    log(f"saved: {args.output}")
    # check the saved file (after rounding to float32 as stored in STL)
    Vs, Fs = weld(read_stl(args.output))
    As = 0.5 * np.linalg.norm(np.cross(Vs[Fs[:, 1]] - Vs[Fs[:, 0]], Vs[Fs[:, 2]] - Vs[Fs[:, 0]]), axis=1)
    open_e, dup_e = edge_report(Fs)
    ndeg = int((As < 1e-6).sum()) + (len(F) - len(Fs))
    print()
    print(f"  original volume : {vol0 / 1000:10.2f} ml")
    print(f"  hollowed volume : {vol1 / 1000:10.2f} ml")
    print(f"  resin saved     : {(vol0 - vol1) / 1000:10.2f} ml ({100 * (1 - vol1 / vol0):.1f} %)")
    print(f"  mesh closed     : {'YES' if open_e == 0 and dup_e == 0 else f'NO ({open_e} open, {dup_e} duplicated)'}")
    print(f"  degenerate      : {ndeg}")
    print(f"  triangles       : {len(Fs):,}")
    ok = open_e == 0 and dup_e == 0 and ndeg == 0
    return 0 if ok else 2


def add_hollow_args(ap):
    ap.add_argument("--wall", type=float, default=4.0, help="outer wall thickness in mm (4.0)")
    ap.add_argument("--cell-angle", dest="cell_angle", type=float, default=30.0,
                    help="honeycomb rotation about the vertical in degrees (30). 30 is best when tilting about Y")
    ap.add_argument("--cell", type=float, default=24.0,
                    help="honeycomb cell size in mm, across flats, from rib centre to rib centre (24.0)")
    ap.add_argument("--rib", type=float, default=2.5, help="honeycomb rib thickness in mm (2.5)")
    ap.add_argument("--voxel", type=float, default=1.0,
                    help="resolution of the inside in mm (1.0). Smaller is smoother, slower and gives more triangles")
    ap.add_argument("--zstep", type=float, default=5.0,
                    help="vertical step of the inner surface in mm (5.0). Larger gives a lighter file")
    ap.add_argument("--hole", type=float, default=6.0,
                    help="diameter of holes through the ribs in mm, 0 disables them (6.0)")
    ap.add_argument("--hole-top", dest="hole_top", type=float, default=1.0,
                    help="minimum distance from the top of a hole to the cell ceiling in mm (1.0)")
    ap.add_argument("--hole-max", dest="hole_max", type=float, default=5.0,
                    help="maximum distance from the top of a hole to the cell ceiling in mm (5.0)")
    ap.add_argument("--hole-z", dest="hole_z", type=float, default=None,
                    help="fixed height of the hole axis above the bottom in mm, instead of measuring from the ceiling")
    ap.add_argument("--hole-sides", dest="hole_sides", type=int, choices=(2, 3, 6), default=2,
                    help="how many of its sides each cell drills: 2, 3 or 6 (2)")
    ap.add_argument("--no-repair", dest="repair", action="store_false",
                    help="skip automatic repair of the input mesh")
    ap.add_argument("--repair-tol", dest="repair_tol", type=float, default=1e-3,
                    help="vertices closer than this are merged during repair, in mm (0.001)")
    ap.add_argument("--max-hole", dest="max_hole", type=int, default=200,
                    help="largest hole filled automatically, in edges (200)")
    ap.add_argument("--no-honeycomb", dest="honeycomb", action="store_false",
                    help="outer wall only, no honeycomb")
    ap.add_argument("--tol", type=float, default=0.01,
                    help="tolerance for detecting the bottom plane in mm (0.01)")
    return ap


def finish_args(args, suffix="_hollow.stl"):
    if args.rib is None:
        args.rib = args.wall
    if not args.output:
        base = args.input[:-4] if args.input.lower().endswith(".stl") else args.input
        args.output = base + suffix
    if args.honeycomb and args.rib >= args.cell:
        sys.exit("ERROR: the rib must be thinner than the cell.")
    if args.voxel > min(args.wall, args.rib if args.honeycomb else args.wall) / 2:
        print("NOTE: voxel is coarse compared to the wall or rib, use at most half of that value.")
    return args


def main():
    ap = argparse.ArgumentParser(
        description="Hollow STL models for SLA printing: open bottom and vertical honeycomb.")
    ap.add_argument("input", help="input STL")
    ap.add_argument("-o", "--output", help="output STL (default <name>_hollow.stl)")
    add_hollow_args(ap)
    args = finish_args(ap.parse_args())
    sys.exit(hollow(args))


if __name__ == "__main__":
    main()
