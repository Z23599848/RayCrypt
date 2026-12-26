# RayCrypt

An experimental research prototype for representing data through geometric ray–surface intersections.

RayCrypt explores a question: **can a data table be represented as a geometric environment, then queried through the path of a ray?** The idea connects data representation, analytical geometry, and classical optics.

> **Experimental status:** this repository now includes a deterministic, pure-Python stdlib reference engine (`raycrypt`), CLI, empirical sensitivity analyzer, and unit tests. It is **not** a validated cryptosystem, secure hash, or compression algorithm. Security, irreversibility, collision resistance, and storage savings have not been established. **Do not use RayCrypt to protect sensitive data.**

## Quickstart

Requires Python 3.10+ with **zero external runtime dependencies**.

```sh
git clone https://github.com/Z23599848/RayCrypt.git
cd RayCrypt
python -m unittest discover -s tests -v
```

Optional editable install (exposes the `raycrypt` console script):

```sh
python -m pip install -e .
```

## CLI examples

### Validate a scene configuration

```sh
python -m raycrypt validate schema.json
```

### Trace a ray through `schema.json`

Default mode (`reflect`):

```sh
python -m raycrypt trace schema.json
```

```text
RayCrypt Trace | mode=reflect | precision=float64 | bounces=1 | stopped=escaped
Symbols: '2'
  #1  face=bottom side=outside sym=2 event=reflect t=10.247 pt=[1, -5, 2]
```

Internal cavity trace (`enter_and_reflect` enters the first exterior face and reflects internally up to `max_bounces`, handling exact edge/corner ties cleanly):

```sh
python -m raycrypt trace schema.json --mode enter_and_reflect
```

```text
RayCrypt Trace | mode=enter_and_reflect | precision=float64 | bounces=8 | stopped=max_bounces
Symbols: '2acbafab'
  #1  face=bottom side=outside sym=2 event=enter   t=10.247 pt=[1, -5, 2]
  #2  face=top    side=inside  sym=a event=reflect t=10.247 pt=[2, 5, 4]
  #3  face=front  side=inside  sym=c event=reflect t=5.12348 pt=[2.5, 0, 5]
  #4  face=bottom side=inside  sym=b event=reflect t=5.12348 pt=[3, -5, 4]
  #5  face=top    side=inside  sym=a event=reflect t=10.247 pt=[4, 5, 2]
  #6  face=right  side=inside  sym=f event=reflect t=10.247 pt=[5, -5, 0] [corner/edge]
  #7  face=top    side=inside  sym=a event=reflect t=10.247 pt=[4, 5, -2]
  #8  face=bottom side=inside  sym=b event=reflect t=10.247 pt=[3, -5, -4]
```

Snell's law refraction mode (`refract`, with total internal reflection fallback when `n1 > n2` beyond the critical angle):

```sh
python -m raycrypt trace schema.json --mode refract --ior-outside 1.0 --ior-inside 1.5
```

```text
RayCrypt Trace | mode=refract | precision=float64 | bounces=2 | stopped=escaped
Symbols: '2a'
  #1  face=bottom side=outside sym=2 event=refract t=10.247 pt=[1, -5, 2]
  #2  face=top    side=inside  sym=a event=refract t=10.1075 pt=[1.6576, 5, 3.31519]
```

### Encode and decode symbol strings

```sh
python -m raycrypt encode schema.json acebdf12a > encoded.json
python -m raycrypt decode schema.json encoded.json
```

Expected decoded output: `acebdf12a`

Single-ray sequences can also be decoded directly with `decode`, or piped via `-`:

```sh
python -m raycrypt encode schema.json acebdf | python -m raycrypt decode schema.json -
```

### Empirical sensitivity study

```sh
python -m raycrypt sensitivity schema.json --mode enter_and_reflect --deltas 0 1e-6 1e-3 1e-2 1e-1
```

Both angular perturbations (`delta_theta_rad`) and box-dimension perturbations (`width`, `height`, `depth`, or `all`) are reported with Hamming distance, divergence ratio, first diverging bounce index, endpoint Euclidean distance, and exit-angle difference. Pass `--precision decimal128` for 34-digit IEEE 754 `decimal128` arithmetic.

> Sensitivity to small perturbations is a numerical property of piecewise-planar reflections (for example, `schema.json` hits the `[5, -5, 0]` edge on bounce #6). It does **not** prove cryptographic diffusion or security.

## Architecture

| Module | Responsibility |
| --- | --- |
| [`raycrypt/schema.py`](raycrypt/schema.py) | Validates scene JSON backwards-compatible with [`schema.json`](schema.json) (`metadata`, `geometry`, `laser_settings`, `incident_dictionary`), supporting `float64` and `decimal128` modes plus optional `interaction_mode`, `ior_outside`, and `ior_inside`. |
| [`raycrypt/geometry.py`](raycrypt/geometry.py) | Exact analytical ray–plane and ray–box slab intersection solver, inside/outside normal orientation, specular reflection, Snell's law refraction with TIR fallback, corner/edge/grazing detection, and `float64` / 34-digit `decimal128` math helpers. |
| [`raycrypt/codec.py`](raycrypt/codec.py) | Deterministic forward ray tracer (`trace_ray`) and analytical unfolded-box ray-aiming encoder (`encode_message`) / decoder (`decode_rays`) with round-trip verification. |
| [`raycrypt/sensitivity.py`](raycrypt/sensitivity.py) | Empirical angular and box-dimension perturbation sweeps (`analyze_angular_sensitivity`, `analyze_dimension_sensitivity`). |
| [`raycrypt/cli.py`](raycrypt/cli.py) | `python -m raycrypt` CLI (`validate`, `trace`, `encode`, `decode`, `sensitivity`). |
| [`tests/test_raycrypt.py`](tests/test_raycrypt.py) | Unit, physics, precision, edge-case, round-trip codec, sensitivity, and CLI smoke tests. |

### Note on the analytical encoder

Inside an unperturbed rectangular specular box, a bouncing ray unfolds into a straight line through an infinite lattice of mirrored copies. Along any single axis, consecutive hits must strictly alternate between opposite faces (e.g., `top` / `bottom`).

- When a substring is realizable by a single straight line in the unfolded lattice (e.g., `acebdf`), `encode_message` solves a maximum-clearance linear program (pure-Python single-phase Simplex with Bland's rule) to emit a single `(origin, direction)` ray.
- When a message contains repeated consecutive symbols (e.g., `aa`), non-alternating axis sequences (e.g., `aca`), or mixed `inside_value`/`outside_value` labels, `encode_message` partitions it greedily into exact verified ray segments.

## Configuration format

[`schema.json`](schema.json) is a **sample scene configuration**, despite its filename. It describes:

- A cube centered at `[0, 0, 0]`, with `width`, `height`, and `depth` of `10`.
- A ray starting at `[0, -15, 0]`, with direction `[0.1, 1.0, 0.2]`.
- `max_bounces: 8` and `precision: "float64"` (or `"decimal128"`).
- Six named axis-aligned faces (`top`, `bottom`, `front`, `back`, `left`, `right`), each with distinct `inside_value` (`a`–`f`) and `outside_value` (`1`–`6`) labels.

Optional `laser_settings` extensions supported by the engine:

- `interaction_mode`: `"reflect"` (default), `"refract"`, or `"enter_and_reflect"`.
- `ior_outside`: refractive index outside the box (`>= 1.0`, default `1.0`).
- `ior_inside`: refractive index inside the box (`>= 1.0`, default `1.5`).

## Research scope and limitations

- **Geometric data mapping:** Implemented as a deterministic, reproducible testbed in `raycrypt`.
- **Encryption / hashing concepts:** Unvalidated. Sensitivity alone does not imply cryptographic strength; any security claim would require a formal threat model, key definition, cryptanalysis, and independent review.
- **Geometric approximation / compression:** Not implemented. Encoding symbol strings as floating-point ray initial conditions expands storage rather than compressing it.

## Milestones

- [x] Specify ray, surface, coordinate, and data-encoding conventions.
- [x] Implement a deterministic analytical ray–surface intersection engine (`float64` and `decimal128`).
- [x] Add reproducible tests for hits, misses, reflection, Snell refraction + TIR, corners/edges, and grazing cases.
- [x] Define a round-trip verified ray-aiming encoding/decoding pair (`encode_message` / `decode_rays`).
- [x] Add empirical angular and scene-dimension perturbation sensitivity metrics.
- [ ] Benchmark storage and execution time against simple baselines.
- [ ] Evaluate any proposed security application separately, with a documented threat model and independent review.

Contributions that turn an open question into a small, reproducible experiment are welcome. Please include assumptions, a runnable example, and evidence for any claimed result.

## Author and licence

Created by **Ali Ganji**. Licensed under the [Apache License 2.0](LICENSE).
