# hollow-hex

[![tests](https://github.com/rarekolesar-cyber/hollow-hex/actions/workflows/tests.yml/badge.svg)](https://github.com/rarekolesar-cyber/hollow-hex/actions/workflows/tests.yml)

Hollow STL models for SLA 3D printing and leave a vertical honeycomb inside. One command, one STL in, one STL out.

![Demo part seen from below and cut in half](docs/preview.png)

Solid SLA parts waste resin, and plainly hollowed parts lose stiffness. hollow-hex keeps an outer wall, fills the inside with vertical hexagonal channels, and opens the flat bottom so resin can drain.

## What it does

* Keeps the outer surface as it is. Only the bottom plane changes, because it gets the openings.
* Drills small holes through the ribs near the ceiling of each cell, so neighbouring channels are connected.
* Repairs simple mesh errors first: cracks, duplicate triangles, wrong normals and small holes.
* Reads its own output back and reports whether the mesh is closed.

On the demo part above (a 90 mm dome) it removes 61.5 % of the volume.

## Install

Python 3.10 or newer. From a copy of this repository:

```
pip install .
```

## Use

Orient the model first. The flat face you want open must be at the lowest Z.

```
hollow-hex part.stl
hollow-hex part.stl -o part_hollow.stl --wall 4 --cell 24 --rib 2.5
hollow-hex part.stl --no-honeycomb
```

Try it on the demo part:

```
python examples/make_example.py dome.stl
hollow-hex dome.stl
```

| Option | Default | Meaning |
|---|---|---|
| `--wall` | 4.0 | outer wall thickness, mm |
| `--cell` | 24.0 | honeycomb cell size across flats, mm |
| `--rib` | 2.5 | rib thickness, mm |
| `--hole` | 6.0 | diameter of holes through ribs, mm, 0 disables them |
| `--hole-sides` | 2 | sides drilled per cell: 2, 3 or 6 |
| `--voxel` | 1.0 | resolution of the inside, mm |
| `--no-honeycomb` | | outer wall only |

Run `hollow-hex --help` for all options.

## Limits

* The model needs a flat face at the lowest Z. Without one the tool stops with an error.
* The inner surface is approximate. It depends on `--voxel`, and on curved parts the wall can locally be a few tenths of a millimetre thinner than requested.
* Cavities that do not reach the bottom stay solid, and the tool warns about them.
* It does not add supports and does not check strength. Test the settings for your resin and printer before using parts under load.

## Tests

```
pip install -e ".[test]"
pytest
```

## Contributing

Issues and pull requests are welcome. If a model fails, please attach the smallest STL that shows the problem, and only files you are allowed to share.

## License

MIT, see [LICENSE](LICENSE). Made by Rare Kolesar, https://rarekolesar.com/en/
