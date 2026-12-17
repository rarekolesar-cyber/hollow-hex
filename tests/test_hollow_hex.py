import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

import hollow_hex as H  # noqa: E402
from make_example import dome  # noqa: E402


def box(size=60.0):
    v = np.array([[x, y, z] for x in (0, size) for y in (0, size) for z in (0, size)], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                  [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


def run(monkeypatch, tmp_path, verts, faces, *options):
    src, dst = tmp_path / "in.stl", tmp_path / "out.stl"
    H.write_stl(str(src), verts, faces)
    monkeypatch.setattr(sys, "argv", ["hollow_hex", str(src), "-o", str(dst), *options])
    with pytest.raises(SystemExit) as e:
        H.main()
    return e.value.code, dst


def check_closed(path):
    v, f = H.weld(H.read_stl(str(path)))
    assert H.edge_report(f) == (0, 0)
    return v, f


@pytest.mark.parametrize("options", [(), ("--no-honeycomb",), ("--hole", "0"), ("--hole-sides", "6")])
@pytest.mark.parametrize("shape", [box, dome])
def test_result_is_closed_and_lighter(monkeypatch, tmp_path, shape, options):
    verts, faces = shape()
    code, dst = run(monkeypatch, tmp_path, verts, faces, *options)
    assert code == 0
    v, f = check_closed(dst)
    assert 0 < H.signed_volume(v, f) < H.signed_volume(verts, faces)


def test_outer_vertices_are_untouched(monkeypatch, tmp_path):
    verts, faces = dome()
    _, dst = run(monkeypatch, tmp_path, verts, faces)
    v, _ = check_closed(dst)
    out = {tuple(p) for p in v.astype(np.float32)}
    outer = verts[verts[:, 2] > 0].astype(np.float32)
    assert all(tuple(p) in out for p in outer)


def test_wall_only_volume_matches_theory(monkeypatch, tmp_path):
    verts, faces = box(60.0)
    _, dst = run(monkeypatch, tmp_path, verts, faces, "--no-honeycomb", "--wall", "4")
    v, f = check_closed(dst)
    expected = 60.0 ** 3 - 52.0 * 52.0 * 56.0
    assert H.signed_volume(v, f) == pytest.approx(expected, rel=0.02)


def test_missing_triangle_is_repaired(monkeypatch, tmp_path):
    verts, faces = dome()
    code, dst = run(monkeypatch, tmp_path, verts, np.delete(faces, 500, axis=0))
    assert code == 0
    check_closed(dst)


def test_model_without_flat_bottom_is_rejected(monkeypatch, tmp_path):
    v = np.array([[0, 0, -20], [20, 0, 0], [0, 20, 0], [-20, 0, 0], [0, -20, 0], [0, 0, 20]], float)
    f = np.array([[5, 1, 2], [5, 2, 3], [5, 3, 4], [5, 4, 1], [0, 2, 1], [0, 3, 2], [0, 4, 3], [0, 1, 4]])
    code, dst = run(monkeypatch, tmp_path, v, f)
    assert "no flat bottom" in str(code)
    assert not dst.exists()
