"""Create a small demo part (a dome on a flat base) as a binary STL."""
import sys

import numpy as np

sys.path.insert(0, "src")
from hollow_hex import write_stl


def dome(radius=45.0, height=60.0, n=96, m=32):
    """Closed, outward oriented dome with a flat bottom at Z = 0."""
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    verts = [[0.0, 0.0, 0.0]]
    for i in range(m):
        t = i / m * np.pi / 2
        r, z = radius * np.cos(t), height * np.sin(t)
        verts += [[r * np.cos(a), r * np.sin(a), z] for a in ang]
    verts.append([0.0, 0.0, height])
    top = len(verts) - 1
    faces = []
    for j in range(n):
        k = (j + 1) % n
        faces.append([0, 1 + k, 1 + j])
        for i in range(m - 1):
            a, b = 1 + i * n + j, 1 + i * n + k
            faces += [[a, b, b + n], [a, b + n, a + n]]
        faces.append([1 + (m - 1) * n + j, 1 + (m - 1) * n + k, top])
    return np.array(verts), np.array(faces)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "dome.stl"
    write_stl(out, *dome())
    print("saved:", out)
