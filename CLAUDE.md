# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

Python analysis tools for MINI-RAMSES cosmological simulation outputs. The code reads unformatted Fortran binaries into NumPy-backed objects, builds halo histories, and produces merger trees, SHAM/clustering statistics, and HEALPix lightcone maps.

There is no package metadata, build step, linter config, or test suite. Modules are flat scripts in `src/`, and they import each other by bare name (`import ramses as ram`), so run from `src/` or put `src/` on `PYTHONPATH`.

```bash
# Build tracks for snapshots 1..100 and plot a merger tree (the only CLI entry point)
python src/mergertrees.py 100 14 --path /path/to/sim --ncores 8 --color-by mass -o tree_14.png
```

Dependencies are not pinned. Core modules need numpy, scipy, matplotlib, astropy, and tqdm. `halos.py` and `sham.py` also need treecorr and pyccl, and `lightcone.py` needs healpy. The default cluster Python (anaconda3/2023.3, 3.10) has no healpy, so the lightcone code needs a different environment.

## Architecture

Data flows in one direction:

```
ramses.py      (raw readers: rd_info, rd_part, rd_cell, rd_clump, ...)
    -> mk_tracks.py  (mk_track: per-snapshot tree + clump data into (ngal, nsnapshots) arrays)
        -> mergertrees.py  (MergerTree: layout and plotting)
        -> halos.py        (Simulation: masks, sorting, 2PCF, HMF; uses sham.py)
lightcone.py   (LightconeReader: separate path from shell files to HEALPix maps; takes an Info object)
```

- `miniramses.py` and `ramses.py` are the same code. They differ only in the `import ... as ram` lines in docstrings and two blank lines. Apply any reader change to both files. Every other module imports `ramses` (the simulations are now ramses2 runs; `miniramses.py` is kept for the old mini-ramses outputs).
- `mk_track` needs a simulation run with `merger_tree=.true.`. The final snapshot fixes `ngal`, and snapshots are read in parallel with `multiprocessing.Pool`. Extra kwargs are forwarded to the readers, which is how `path=` reaches them.
- `mk_track` returns a dict, and that dict is the interface between the pipeline stages. Column `j` corresponds to snapshot `j + 1`. The `fields` argument picks the keys (`DEFAULT_FIELDS`, any name in `ALL_FIELDS`), and the registry at the top of `mk_tracks.py` says where each field comes from.
- `mk_track` drops tracks whose mass never exceeds `min_part` particle masses (default 200), so row `i` is not `birth_id - 1`. Use `tracks['birth_id'].max(axis=1)` for the ID of each row (`birth_id` is 0 before birth). `MergerTree` does this through `bids` and `row_of`. Build merger trees with `min_part=0`, because a halo that merges into a dropped halo is cut off from the tree. The CLI already does this.
- One tracked object is one merger-tree branch. Mergers are encoded by `merging_id`, which is the `birth_id` of the merge target. This is why `mergertrees.py` is simpler than the RAMSES `mergertreeplot.py` it ports.
- `pop` values are `1` central, `-1` satellite, `0` no matched clump, `nan` permanently orphaned or merged.
- `rd_clump` computes derived fields on load (`m200c`, `v200c`, `rs`, `mmax`, `vmax`, `rtidal`, and the `is_central`-style flags). These use `rho_m = 1` in code units.
- `halos.Simulation` caches tracks as `{path}/{sim_name}_S{sigma}_W{window}_P{min_part}[_F{hash}]_tracks[_smoothed].npy` and loads that file if it exists. `_F{hash}` appears only when `fields` differs from `DEFAULT_FIELDS`. `sim_name` is the last `/`-separated segment of `path`, so a trailing slash gives an empty name. The `smooth` option only changes the filename: `make_tracks` always calls `mk_track` with `bins=1`.

## Conventions

- All quantities are in code units unless converted with the `unit_*` factors from `rd_info`. `rd_info(..., units=True)` attaches astropy units, and `mergertrees.py` needs that for physical colorbars. Its CLI does not pass `units=True`, so CLI colorbars stay in code units.
- Arrays are dimension-first: `p.pos[0]` is x for all particles, and `c.u[0]` is density for all cells.
- Snapshot directories use five digits (`output_00012/` for `nout=12`, from `zfill(5)`). The docstrings and `docs/` show six digits, which is out of date.
- Options are passed as `**kwargs` and read with `kwargs.get(...)`, so a misspelled option is silently ignored.
- Mass smoothing moves mass into post-merger snapshots and distorts merger times. Keep `bins=1` for merger trees. `MergerTree` warns when it detects this.

## Known drift

`mk_track` now emits `m200c`, `mpeak`, and `vpeak` instead of `m200` and `mass_max`, and `merge_arr` is gone. `pop` also changed to `1`/`-1`. Other code has not caught up:

- `halos.py` still reads `tracks['m200']` and `tracks['mass_max']`, so `sort_by` with those values raises `KeyError` on fresh tracks. Older cached `.npy` files may still hold the old keys.
- `halos.py` `create_mask` still tests `pop` against `1`, `2`, and `3`, so satellite and most-massive-central selections come back empty on fresh tracks.
- `mergertrees.py` applies its unit conversions and labels only to `m200` and `r200`, so `color_by='m200c'` stays in code units and `color_by='m200'` fails on fresh tracks.
- `docs/MK_TRACKS.md` lists the old keys and a `bins` default of 10. The code default is 1, and `mass_max` is no longer a `mk_track` option. It also does not cover `fields` or `min_part`.
- `docs/MINIRAMSES.md` lists `r200` and `c200` on `ClumpCat` (now `r200c`, `c200c`) and describes `LightconeReader` as part of `miniramses.py` (it is in `lightcone.py`).
- `README.md` calls the merger-tree module `mergertree.py` (it is `mergertrees.py`).

Check `ALL_FIELDS` in `mk_tracks.py` before relying on a track key from the docs.
