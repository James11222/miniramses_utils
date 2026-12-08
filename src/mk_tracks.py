"""
RAMSES Particle Track Analysis - Optimized Parallel Version
=============================================================

This module provides utilities for reading and analyzing particle/tracer outputs
from ramses2 simulations. It builds time-series histories for tracked objects
including positions, velocities, masses, and halo properties.

Main Functions:
- mk_track: Build particle tracking histories across simulation outputs
- collect: Recursively collect merger tree branches
- plot_mass: Visualize mass evolution along merger branches
- plot_traj: Visualize spatial trajectories
- plot_tree: Visualize complete merger tree structure
"""

import numpy as np
import ramses as ram
import matplotlib.pyplot as plt
from multiprocessing import Pool, cpu_count
from functools import partial
from tqdm import tqdm
import astropy.units as u

# Set random seed for reproducibility
np.random.seed(42)

# =============================================================================
# TRACK FIELDS
# =============================================================================

# Tracks returned by mk_track when `fields` is not given
DEFAULT_FIELDS = ('aexp', 'vmax', 'mass', 'm200c', 'x', 'y', 'z', 'peak_id',
                  'm200c_peak', 'vmax_peak', 'mass_peak', 'pop', 'birth_id',
                  'tracking_id', 'merging_id')

# Per-snapshot scalars read from Info, the same for every tracked object
INFO_FIELDS = ('aexp', 'texp')

# Read from the tree particles, so defined for every tracked object
PART_FIELDS = {
    'x': lambda t: t.pos[0],
    'y': lambda t: t.pos[1],
    'z': lambda t: t.pos[2],
    'vx': lambda t: t.vel[0],
    'vy': lambda t: t.vel[1],
    'vz': lambda t: t.vel[2],
    'birth_id': lambda t: t.birth_id,
    'tracking_id': lambda t: t.tracking_id,
    'merging_id': lambda t: t.merging_id,
    # Halo patch the tracer particle sits in (from peak_tree), also set for
    # orphans; 0 when the particle is outside every patch
    'halo_id': lambda t: t.halo_id,
}

# Read from the clump catalog, only for matched, non-orphan, non-merged objects
CLUMP_FIELDS = ('vmax', 'mass', 'm200c', 'r200c', 'c200c', 'rmax', 'mpatch')

# Built in process_snapshot from the clump match
SPECIAL_FIELDS = ('peak_id', 'pop')

# Running peaks computed in mk_track: {output field: field it is the peak of}
DERIVED_FIELDS = {'m200c_peak': 'm200c', 'vmax_peak': 'vmax', 'mass_peak': 'mass'}

# Tracks flag_orphans and flag_merged need to build pop
POP_INPUTS = ('tracking_id', 'merging_id', 'aexp')

# Built in mk_track from vmax_peak by abundance matching at each snapshot
SHAM_FIELDS = ('above_thresh',)

# ALL FIELDS: this represents every available field constructed from the clump catalogues
ALL_FIELDS = (INFO_FIELDS + tuple(PART_FIELDS) + CLUMP_FIELDS + SPECIAL_FIELDS
              + tuple(DERIVED_FIELDS) + SHAM_FIELDS)


def compute_running_peak(y, window_size=3):
    """
    Compute the running maximum of the trailing average of y.

    Parameters
    ----------
    y : array-like
        Dependent variable to average (e.g., mass)
    window_size : int, default=3
        Number of points in the trailing window

    Returns
    -------
    y_peak : ndarray
        Same shape as y. y_peak[k] is the largest trailing average up to
        point k. The first window_size - 1 points average what is available.
    """
    y = np.asarray(y, dtype=float)
    n = np.arange(1, y.size + 1)
    y_ave = np.convolve(y, np.ones(window_size))[:y.size] / np.minimum(n, window_size)
    return np.maximum.accumulate(y_ave)


def flag_orphans(pop, tracking_id, aexp):
    """Set pop to -1 from the snapshot where tracking_id shuts off permanently."""
    tracked = tracking_id != 0
    tracked_before = np.logical_or.accumulate(tracked, axis=1)
    tracked_later = np.logical_or.accumulate(tracked[:, ::-1], axis=1)[:, ::-1]
    pop[tracked_before & ~tracked_later & (aexp > 0)] = -1


def flag_merged(pop, merging_id, aexp):
    """Set pop to nan from the snapshot where merging_id turns on."""
    merged = merging_id != 0
    merged_before = np.logical_or.accumulate(merged, axis=1)
    merged_later = np.logical_or.accumulate(merged[:, ::-1], axis=1)[:, ::-1]
    pop[merged_before & merged_later & (aexp > 0)] = np.nan


def flag_above_thresh(vmax_peak, merging_id, aexp, n_keep, verbose=True):
    """
    Flag the n_keep tracks with the largest vmax_peak at each snapshot.

    Parameters
    ----------
    vmax_peak : ndarray, shape (ngal, nsnap)
        Running peak vmax [physical km/s]
    merging_id : ndarray, shape (ngal, nsnap)
        birth_id of the merge target (0 if not merged)
    aexp : ndarray, shape (ngal, nsnap)
        Expansion factor (0 where the track does not exist)
    n_keep : int
        Number of objects above the number density threshold
        (nthresh * L_box**3)
    verbose : bool, optional
        Warn at snapshots with fewer candidates than n_keep (default: True)

    Returns
    -------
    ndarray of int8, shape (ngal, nsnap)
        1 where the track is among the top n_keep in vmax_peak, else 0
    """
    # Merged tracks are gone, so drop them from the ranking (same mask as flag_merged).
    # Centrals, satellites and orphans (frozen vmax_peak) all stay in.
    merged = merging_id != 0
    merged_before = np.logical_or.accumulate(merged, axis=1)
    merged_later = np.logical_or.accumulate(merged[:, ::-1], axis=1)[:, ::-1]
    candidate = (aexp > 0) & (vmax_peak > 0) & ~(merged_before & merged_later)

    above = np.zeros(vmax_peak.shape, dtype=np.int8)
    for j in range(vmax_peak.shape[1]):
        # Rank this snapshot's candidates by vmax_peak, largest first
        icand = np.where(candidate[:, j])[0]
        if icand.size == 0:
            continue
        if verbose and icand.size < n_keep:
            print(f"Warning: snapshot {j + 1} has {icand.size} candidates < {n_keep}; flagging all")
        order = np.argsort(vmax_peak[icand, j])[::-1]

        # Flag the top n_keep candidates
        above[icand[order[:n_keep]], j] = 1

    return above


def resolve_fields(fields):
    """
    Work out which per-snapshot fields must be read to build `fields`.

    Parameters
    ----------
    fields : iterable of str
        Field names requested from mk_track

    Returns
    -------
    tuple of str
        Requested fields with derived fields replaced by their inputs, plus
        the inputs of pop, plus `mass`, which the min_part mask always needs

    Raises
    ------
    ValueError
        If a name is not in ALL_FIELDS
    """
    fields = tuple(fields)
    unknown = [f for f in fields if f not in ALL_FIELDS]
    if unknown:
        raise ValueError(f"Unknown track fields {unknown}. Valid fields: {ALL_FIELDS}")

    raw_fields = ['mass']
    for f in fields:
        if f in DERIVED_FIELDS:
            # Running peaks are only defined where m200c and aexp are positive
            needed = (DERIVED_FIELDS[f], 'm200c', 'aexp')
        elif f == 'pop':
            needed = ('pop',) + POP_INPUTS
        elif f == 'above_thresh':
            # Needs vmax_peak (and its inputs) plus merging_id for the merged mask
            needed = ('vmax', 'm200c', 'aexp', 'merging_id')
        else:
            needed = (f,)
        raw_fields.extend(n for n in needed if n not in raw_fields)

    return tuple(raw_fields)


# =============================================================================
# CORE PARALLELIZATION FUNCTIONS
# =============================================================================

def process_snapshot(iout, ngal, ind, sigma, verbose, fields, kwargs):
    """
    Process a single simulation snapshot in parallel.

    Reads tree particle data and clump catalogs for one output, extracts
    the requested fields for all tracked particles.

    Parameters
    ----------
    iout : int
        Output number to process
    ngal : int
        Total number of tracked galaxies/halos
    ind : array-like
        Sorted indices of birth_ids
    sigma : float
        Scatter to apply to vmax (lognormal sigma)
    verbose : bool
        Print diagnostic information
    fields : tuple of str
        Per-snapshot fields to extract, as returned by resolve_fields
    kwargs : dict
        Additional arguments for ramses readers

    Returns
    -------
    dict or None
        Dictionary with `iout` and one (ngal,) array per name in `fields`,
        or None if failed/empty
    """

    # -------------------------------------------------------------------------
    # Read snapshot data
    # -------------------------------------------------------------------------
    try:
        tt = ram.rd_part(iout, prefix="tree", peak=True, silent=True, **kwargs)
        info = ram.rd_info(iout, **{**kwargs, 'units': True})
    except FileNotFoundError:
        return None  # Peak data doesn't exist
    except Exception as e:
        if verbose:
            print(f"Warning: Failed to read snapshot {iout}: {e}")
        return None

    # Skip empty snapshots
    if tt.npart == 0:
        return None

    # if verbose: # the number of tree particles at each snapshot
    #     print(iout, tt.npart)

    # -------------------------------------------------------------------------
    # Read clump catalog
    # -------------------------------------------------------------------------
    try:
        cc = ram.rd_clump(iout, silent=True, **kwargs)
    except FileNotFoundError:
        if verbose:
            print(f"Warning: No clump data for snapshot {iout}, skipping")
        return None
    except Exception as e:
        if verbose:
            print(f"Warning: Failed to read clump data for snapshot {iout}: {e}")
        return None

    # -------------------------------------------------------------------------
    # Match tracked particles to clumps
    # -------------------------------------------------------------------------
    ii = np.argsort(tt.birth_id)  # Sort by birth_id for consistent ordering
    ntrack = ii.size

    peak_id = tt.peak_id[ii]
    order = np.argsort(cc.index)
    pos = np.searchsorted(cc.index, peak_id, sorter=order)
    ipeak = order[np.minimum(pos, cc.index.size - 1)]

    matched = (peak_id > 0) & (cc.index[ipeak] == peak_id)
    orphan = tt.tracking_id[ii] == 0
    merged = tt.merging_id[ii] > 0

    # =========================================================================
    # TEMPORARY FIX (2026-12-05): shared peak claims at off-tree-step outputs.
    # REMOVE once ramses2 runs the tree step (tree_in_peak) at every output step.
    #
    # With nstep_per_tree > 1, outputs that fall between tree steps get fresh
    # peak_ids from the output clump finder but stale tracking/merging flags.
    # Tracers of subclumps that dissolved since the last tree step then carry
    # the host's peak_id and still look live, so several live tree particles
    # claim one peak. Only the oldest (smallest birth_id) owns the clump, as
    # min_tree_id does in RAMSES; the others get no clump fields and pop = 0
    # at this output. No-op on outputs (and runs) without shared claims.
    # =========================================================================
    claim = matched & ~orphan & ~merged
    rows = np.where(claim)[0]  # already in birth_id order (ii sorts by birth_id)
    _, first = np.unique(peak_id[rows], return_index=True)  # oldest claimant per peak
    owner = np.zeros(ntrack, dtype=bool)
    owner[rows[first]] = True
    shared = claim & ~owner  # non-owner claimants
    live = claim & owner  # Halo properties only for these
    assert np.unique(peak_id[live]).size == live.sum(), 'a peak has more than one owner'
    if verbose and shared.any():
        print(f"Output {iout}: {shared.sum()} tree particles share a peak with an older one")
    # =========================================================================
    # END TEMPORARY FIX (without it: live = matched & ~orphan & ~merged)
    # =========================================================================

    # -------------------------------------------------------------------------
    # Fill output arrays
    # -------------------------------------------------------------------------
    snap = {f: np.zeros(ngal) for f in fields}

    for f in fields:
        if f == 'texp':
            # units=True gives texp in s; keep tracks in code units
            snap[f][:ntrack] = (info.texp / info.unit_t).to_value(u.dimensionless_unscaled)
        elif f in INFO_FIELDS:
            snap[f][:ntrack] = getattr(info, f)
        elif f in PART_FIELDS:
            snap[f][:ntrack] = PART_FIELDS[f](tt)[ii]
        elif f in CLUMP_FIELDS:
            snap[f][:ntrack][live] = getattr(cc, f)[ipeak[live]]

    # Convert vmax from code units to physical km/s. The code velocity unit
    # scales as 1/aexp (unit_l ~ aexp, unit_t ~ aexp^2), so code-unit vmax from
    # different snapshots cannot be compared. mk_track takes the running peak
    # of vmax (vmax_peak) across snapshots, so the conversion must happen here,
    # with this snapshot's unit_v.
    if 'vmax' in snap:
        snap['vmax'] *= info.unit_v.to(u.km / u.s).value

    if 'peak_id' in snap:
        snap['peak_id'][:ntrack][live] = peak_id[live]

    # Classify Population Type (simplified)
    if 'pop' in snap:
        # TEMPORARY FIX: `& ~shared` keeps non-owner claimants at pop = 0 (see above);
        # REMOVE `& ~shared` together with that block.
        snap['pop'][:ntrack][matched & ~shared & cc.is_central[ipeak]] = 1  # Central
        snap['pop'][:ntrack][matched & ~shared & cc.is_satellite[ipeak]] = 2  # Satellite

    snap['iout'] = iout
    return snap


# =============================================================================
# MAIN TRACKING FUNCTION
# =============================================================================

def mk_track(snapshot, fields=DEFAULT_FIELDS, **kwargs):
    """
    Build time-series tracks for particles across simulation outputs.

    Reads tree/tracer particle outputs and clump catalogs for outputs 1 through
    `snapshot`, constructing complete histories for each tracked object. Supports
    parallel processing across multiple CPU cores.

    Parameters
    ----------
    snapshot : int
        Final output number to process (processes outputs 1 to snapshot inclusive)
    fields : iterable of str, optional
        Tracks to return (default: DEFAULT_FIELDS). Any name in ALL_FIELDS is valid.

    Other Parameters
    ----------------
    n_cores : int, optional
        Number of CPU cores for parallel processing (default: cpu_count() - 1)
    bins : int, optional
        Smoothing window size for mass histories (default: 1)
    sigma : float, optional
        Lognormal scatter to apply to Vmax (default: 0.0)
    window_size : int, optional
        Trailing window size for m200c_peak, vmax_peak and mass_peak (default: 3)
    min_part : int, optional
        Drop tracks whose mass never exceeds min_part particle masses in any
        snapshot (default: 200). Use min_part=0 to keep every ever-resolved track.
    verbose : bool, optional
        Print diagnostic information (default: True)
    nthresh : float, optional
        Comoving number density cut [h^3/Mpc^3] for `above_thresh`. Required
        when `above_thresh` is in `fields` (default: None)

    Returns
    -------
    dict
        One (nkept, snapshot) array per name in `fields`, where nkept is the
        number of tracks that pass the min_part mask. Rows are not indexed by
        birth_id - 1 after masking, so use `birth_id` to identify a row. It is
        0 before an object exists, so tracks['birth_id'].max(axis=1) gives the
        ID of each row. Available fields:
        - aexp : Expansion factor at each output
        - texp : Proper time at each output
        - r200c : Radius enclosing 200 times the critical density
        - c200c : Concentration parameter
        - rmax : Radius of maximum circular velocity
        - vmax : Maximum circular velocity [physical km/s]
        - mass : Halo mass (smoothed if bins > 2)
        - mpatch : Patch mass
        - m200c : Mass enclosed by r200c
        - x, y, z : Cartesian positions
        - vx, vy, vz : Cartesian velocities [code units]
        - peak_id : Associated peak ID
        - pop : Population type (1=central, 2=satellite, -1=permanent orphan,
          0=no matched clump, nan=merged). TEMPORARY FIX: 0 also marks a
          tree particle that shares its peak with an older live one at that
          output (ramses2 nstep_per_tree > 1); remove with the fix in
          process_snapshot.
        - birth_id : ID of the tracked object
        - tracking_id : Tracking ID (0 if orphan)
        - merging_id : birth_id of the merge target (0 if not merged)
        - halo_id : Halo patch ID of the tracer particle, defined for orphans
          too (0 if outside every patch)
        - m200c_peak : Peak smoothed m200c reached up to each output
        - vmax_peak : Peak smoothed vmax reached up to each output [physical km/s]
        - mass_peak : Peak smoothed bound mass reached up to each output
        - above_thresh : 1 if the track is among the nthresh * L_box**3
          non-merged tracks with the largest vmax_peak at that output, else 0
          (int8)

    Examples
    --------
    >>> # Process 100 outputs using 8 cores
    >>> tracks = mk_track(100, n_cores=8)

    >>> # Sequential processing with custom smoothing
    >>> tracks = mk_track(50, n_cores=1, bins=20)

    >>> # Only positions and masses, keeping every ever-resolved track
    >>> tracks = mk_track(100, fields=('x', 'y', 'z', 'mass'), min_part=0)
    """
    # -------------------------------------------------------------------------
    # Parse arguments and initialize
    # -------------------------------------------------------------------------
    fields = tuple(fields)
    raw_fields = resolve_fields(fields)

    verbose = kwargs.get("verbose", True)
    sigma = kwargs.get("sigma", 0.0)
    window_size = kwargs.get("window_size", 3)
    n_cores = kwargs.get("n_cores", cpu_count() - 1)
    nsmooth_in = kwargs.get("bins", 1)
    min_part = kwargs.get("min_part", 200)
    nthresh = kwargs.get("nthresh", None)

    if 'above_thresh' in fields and nthresh is None:
        raise ValueError("above_thresh needs nthresh (comoving number density in h^3/Mpc^3)")

    # Read initial snapshot to determine number of tracks
    info = ram.rd_info(snapshot, **{**kwargs, 'units': True})
    t = ram.rd_part(snapshot, prefix="tree", silent=True, **kwargs)
    ind = np.argsort(t.birth_id)
    ngal = len(ind)

    # Print configuration
    if verbose:
        print(f"Found {ngal} tracks")
        print(f"Using {n_cores} cores for parallel processing")
        print(f"Applying mass smoothing with window size: {nsmooth_in}")
        print(f"Applying scatter to vmax with sigma: {sigma}")
        # print(f"Mass max flag is set to: {mpeak_flag}")
        print(f"Finding maximum m200c, vmax and mass history with window size: {window_size}")

    # Print diagnostics
    if verbose:
        n_orphan = np.sum(t.tracking_id == 0)
        n_clump = np.sum(t.tracking_id > 0)
        n_merged = np.sum(t.merging_id > 0)
        print(f"Found {n_orphan} orphans")
        print(f"Found {n_clump} clumps")
        print(f"Found {n_merged} merged")

    # -------------------------------------------------------------------------
    # Pre-allocate output arrays
    # -------------------------------------------------------------------------
    tracks = {f: np.zeros((ngal, snapshot)) for f in raw_fields}

    # -------------------------------------------------------------------------
    # Process snapshots in parallel
    # -------------------------------------------------------------------------
    process_func = partial(
        process_snapshot,
        ngal=ngal,
        ind=ind,
        sigma=sigma,
        verbose=verbose,
        fields=raw_fields,
        kwargs=kwargs,
    )

    snapshot_range = range(1, snapshot + 1)

    if n_cores > 1:
        with Pool(processes=n_cores) as pool:
            results = list(tqdm(
                pool.imap(process_func, snapshot_range),
                total=snapshot,
                desc="Processing snapshots",
                unit="snapshot",
            ))
    else:
        results = [
            process_func(iout)
            for iout in tqdm(
                snapshot_range,
                desc="Processing snapshots",
                unit="snapshot",
            )
        ]

    # -------------------------------------------------------------------------
    # Combine results from parallel workers
    # -------------------------------------------------------------------------
    if verbose: print("\nCombining results...")

    for result in results:
        if result is not None:
            iloop = result['iout'] - 1
            for f in raw_fields:
                tracks[f][:, iloop] = result[f]

    # -------------------------------------------------------------------------
    # Remove clumps that never have more than min_part particles in any snapshot
    # -------------------------------------------------------------------------
    mask = np.max(tracks['mass'], axis=1) > (min_part / info.npart)
    tracks = {f: track[mask] for f, track in tracks.items()}
    ngal = int(np.sum(mask))

    if verbose:
        print(f"Kept {ngal} of {mask.size} tracks with min_part: {min_part}")

    # -------------------------------------------------------------------------
    # Set pop to -1 once a track has permanently orphaned and to nan once it has
    # merged. flag_merged runs last so an orphan that later merges ends as nan.
    # -------------------------------------------------------------------------
    if 'pop' in tracks:
        flag_orphans(tracks['pop'], tracks['tracking_id'], tracks['aexp'])
        flag_merged(tracks['pop'], tracks['merging_id'], tracks['aexp'])

    # -------------------------------------------------------------------------
    # Apply smoothing to mass histories
    # -------------------------------------------------------------------------
    if verbose: print("\nApplying mass smoothing...")

    mass = tracks['mass']

    for igal in range(ngal):
        msave = mass[igal].copy()  # Save original
        mm = mass[igal]

        ind_nozero = np.where(mm > 0)[0]
        nsmooth = np.min([nsmooth_in, len(ind_nozero)])

        if nsmooth > 2:
            kernel = np.ones(nsmooth) / nsmooth
            mass[igal] = np.convolve(mm, kernel, mode='same')
            # Restore last 10 points to avoid edge artifacts
            mass[igal, -10:] = msave[-10:]

    # -------------------------------------------------------------------------
    # Compute maximum mass histories
    # -------------------------------------------------------------------------
    # vmax_peak is also needed when only above_thresh is requested
    peak_fields = [f for f in DERIVED_FIELDS
                   if f in fields or (f == 'vmax_peak' and 'above_thresh' in fields)]

    if peak_fields:
        if verbose: print("\nComputing maximum m200c, vmax and mass histories...")

        for f in peak_fields:
            tracks[f] = np.zeros((ngal, snapshot))

        for i in range(ngal):
            ind = np.where((tracks["m200c"][i] > 0) & (tracks["aexp"][i] > 0))[0]

            if len(ind) > 0:
                # Map each snapshot from first resolved onward to latest resolved point
                fill = np.searchsorted(ind, np.arange(ind[0], snapshot), side="right") - 1
                for f in peak_fields:
                    source = tracks[DERIVED_FIELDS[f]][i]
                    tracks[f][i, ind[0]:] = compute_running_peak(source[ind], window_size)[fill]

    # -------------------------------------------------------------------------
    # Flag tracks above the nthresh cut in cumulative vmax_peak number density
    # -------------------------------------------------------------------------
    if 'above_thresh' in fields:
        # Comoving box size in Mpc/h (unit_l is physical, so divide by aexp)
        l_box = (info.boxlen / info.aexp).to(u.Mpc).value * info.h
        n_keep = int(round(nthresh * l_box**3))

        if verbose:
            print(f"\nFlagging top {n_keep} tracks per snapshot "
                  f"(nthresh={nthresh} h^3/Mpc^3, L_box={l_box:.1f} Mpc/h)")

        tracks['above_thresh'] = flag_above_thresh(
            tracks['vmax_peak'], tracks['merging_id'], tracks['aexp'], n_keep, verbose)

    # -------------------------------------------------------------------------
    # Package and return results
    # -------------------------------------------------------------------------
    if verbose:
        print("\n✓ Track processing complete!")

    return {f: tracks[f] for f in fields}


# =============================================================================
# MERGER TREE FUNCTIONS
# =============================================================================

def collect(tree, itrack):
    """
    Recursively collect all particles in a merger branch.

    Traces the merger tree to find all particles that eventually merge into
    the target halo identified by `itrack`.

    Parameters
    ----------
    tree : ramses.Part
        Tree particle data with merging_id and birth_id arrays
    itrack : int
        Birth ID of the root halo to trace

    Returns
    -------
    list of int
        Birth IDs of all particles in the merger tree branch

    Examples
    --------
    >>> tree = ram.rd_part(100, prefix="tree")
    >>> merger_tree = collect(tree, itrack=42)
    >>> print(f"Found {len(merger_tree)} halos in merger branch")
    """
    res = [itrack]

    # Breadth-first search through merger tree
    for i in res:
        ind = np.where(tree.merging_id == i)[0]
        if len(ind) > 0:
            children = tree.birth_id[ind].astype(int)
            res.extend(children.tolist())

    return res

