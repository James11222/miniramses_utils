# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Python analysis tools for RAMSES2 cosmological simulation outputs. The code reads unformatted Fortran binaries into NumPy-backed objects, builds halo histories, and produces merger trees and HEALPix lightcone maps.

Mini-ramses is deprecated. The repository name (`miniramses_utils`) is historical.

There is no package metadata, build step, linter config, or test suite. Modules are flat scripts in `src/`, and they import each other by bare name (`import ramses as ram`), so run from `src/` or put `src/` on `PYTHONPATH`.

```bash
# Build tracks for snapshots 1..100 and plot a merger tree (the only CLI entry point)
python src/mergertrees.py 100 14 --path /path/to/sim --ncores 8 --color-by m200c -o tree_14.png
```

Dependencies are not pinned. Core modules need numpy, scipy, matplotlib, astropy, and tqdm. `lightcone.py` needs healpy. The default cluster Python (anaconda3/2023.3, 3.10) has no healpy, so the lightcone code needs a different environment.

## Architecture

Data flows in one direction:

```
ramses.py      (raw readers: rd_info, rd_part, rd_cell, rd_clump, ...)
    -> mk_tracks.py  (mk_track -> Track: per-snapshot tree + clump data into (ngal, nsnapshots) arrays)
        -> mergertrees.py  (MergerTree: layout and plotting)
lightcone.py   (LightconeReader: separate path from shell files to HEALPix maps; takes an Info object)
```

- `ramses.py` is the only reader module. Every module imports it as `import ramses as ram`.
- `src/old/` holds the deprecated mini-ramses code (`miniramses.py`, `halos.py`, `sham.py`). Ignore it, do not edit it, and do not import from it.
- `mk_track(fields, max_snap, path, ncores=1, min_part=1, peak_window=3, **reader_kwargs)` (alias of `Track.build`) needs a simulation run with `merger_tree=.true.`. The final snapshot fixes `ngal`, and snapshots are read in parallel with `multiprocessing.Pool` when `ncores > 1`. Extra kwargs go to the readers; old option names (`bins`, `nthresh`, `n_cores`, `sigma_vmax_peak`, ...) raise `TypeError`.
- `mk_track` returns a `Track`, and that object is the interface between the pipeline stages. Fields are attributes (`track.vmax_peak`) and also keys (`track['vmax_peak']`, `'aexp' in track`), so `MergerTree` takes a Track or an old dict. Column `j` corresponds to snapshot `j + 1`. The `fields` argument picks the public fields (`DEFAULT_FIELDS`, any name in `ALL_FIELDS`), and the registry at the top of `mk_tracks.py` says where each field comes from.
- Building is the costly step; post-processing is cheap and repeatable: `apply_smoothing(fields, window)`, `apply_lognormal_scatter(fields, sigma_dex, seed=42)`, `flag_above_thresh(field, nthresh_arr, aexp_arr)` (adds `above_thresh` and `n_keep`), and `reset()`. The Track keeps the unmodified build arrays and rebuilds the public fields from them in a fixed order (smoothing, running peaks, scatter, above_thresh), so each call replaces its earlier call instead of compounding. Public arrays are read-only. Scatter deviates are fixed per `(seed, field, birth_id)`. `nthresh` is comoving h^3/Mpc^3, interpolated in log10 linearly in aexp, and 0 (no flagging) outside the range of `aexp_arr`.
- `track.save(path)` writes one `.npz` (raw arrays plus a JSON `header` with build params and the recipe; no pickle). `Track.load(path)` re-applies the recipe.
- Track keys follow the `rd_clump` names: `mass`, `mpatch`, `m200c`, `r200c`, `c200c`, `rmax`, `vmax`. Running peaks add a `_peak` suffix (`mass_peak`, `m200c_peak`, `vmax_peak`). Do not use the old `m200`, `r200`, `c200`, or `mass_max` names.
- `mk_track` drops tracks whose mass never exceeds `min_part` particle masses (default 1), so row `i` is not `birth_id - 1`. Use `track.bids` (`birth_id.max(axis=1)`) for the ID of each row (`birth_id` is 0 before birth). `MergerTree` does this through `bids` and `row_of`. Build merger trees with `min_part=0`, because a halo that merges into a dropped halo is cut off from the tree. The CLI already does this.
- One tracked object is one merger-tree branch. Mergers are encoded by `merging_id`, which is the `birth_id` of the merge target. This is why `mergertrees.py` is simpler than the RAMSES `mergertreeplot.py` it ports.
- `pop` values are `1` central, `2` satellite, `0` no matched clump, `-1` permanently orphaned, and `nan` merged.
- `rd_clump` computes derived fields on load (`m200c`, `v200c`, `rs`, `mmax`, `vmax`, `rtidal`, and the `is_central`-style flags). These use `rho_m = 1` in code units.

## Conventions

- All quantities are in code units unless converted with the `unit_*` factors from `rd_info`. The exception is track `vmax` and `vmax_peak`: `mk_track` converts them to physical km/s with each snapshot's `unit_v`, because code velocity units change with `aexp`.
- `rd_info(..., units=True)` attaches astropy units. `mergertrees.py` needs that for physical colorbars of mass (`mass`, `mpatch`, `m200c`, and their peaks) and length (`r200c`, `rmax`) fields. The CLI passes `units=True`. The field labels live in `_LATEX` at the top of `mergertrees.py`.
- Arrays are dimension-first: `p.pos[0]` is x for all particles, and `c.u[0]` is density for all cells.
- Snapshot directories use five digits (`output_00012/` for `nout=12`, from `zfill(5)`). The docstrings and `docs/` show six digits, which is out of date.
- Options are passed as `**kwargs` and read with `kwargs.get(...)`, so a misspelled option is silently ignored.
- Mass smoothing moves mass into post-merger snapshots and distorts merger times. Do not call `apply_smoothing` on `mass` for merger trees. `MergerTree` warns when it detects this.

## Known drift

The docs outside `src/` still describe mini-ramses:

- `README.md` describes mini-ramses and `miniramses.py`, and it calls the merger-tree module `mergertree.py` (it is `mergertrees.py`).
- `docs/MINIRAMSES.md` documents `miniramses.py`. It lists `r200` and `c200` on `ClumpCat` (now `r200c`, `c200c`) and describes `LightconeReader` as part of the reader module (it is in `lightcone.py`).
- `docs/MK_TRACKS.md` describes the old dict-returning `mk_track` with old keys and a `bins` option. It does not cover the `Track` class.

Check `ALL_FIELDS` in `mk_tracks.py` before relying on a track key from the docs.
