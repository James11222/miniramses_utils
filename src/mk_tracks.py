"""
RAMSES Particle Track Analysis
==============================

Build time-series histories of the tree (tracer) particles of a ramses2 run
and post-process them for abundance matching.

The costly step runs once:

>>> track = mk_track(DEFAULT_FIELDS, 100, '/path/to/sim', ncores=8)
>>> track.save('tracks_100.npz')

Everything after that is cheap and can be repeated on the same Track:

>>> track = Track.load('tracks_100.npz')
>>> track.apply_smoothing(['mass'], 5)
>>> track.apply_lognormal_scatter('vmax_peak', 0.05)
>>> track.flag_above_thresh('vmax_peak', [1e-3, 3e-3], [0.5, 1.0])
>>> track.vmax_peak, track.above_thresh

Main objects:
- Track: (ngal, nsnap) arrays as attributes plus the post-processing methods
- mk_track: build a Track from simulation outputs (alias of Track.build)
- collect: recursively collect merger tree branches from a tree particle file
"""

import json
import os
import subprocess
import zlib

import numpy as np
import ramses as ram
from multiprocessing import Pool
from functools import partial
from tqdm import tqdm
import astropy.units as u

# =============================================================================
# TRACK FIELDS
# =============================================================================

# Fields of a Track when `fields` is not given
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

# Read from the clump catalog, only for matched, non-orphan, non-merged objects.
# These are the fields that Track.apply_smoothing accepts.
CLUMP_FIELDS = ('vmax', 'mass', 'm200c', 'r200c', 'c200c', 'rmax', 'mpatch')

# Built in process_snapshot from the clump match
SPECIAL_FIELDS = ('peak_id', 'pop')

# Running peaks: {output field: field it is the peak of}
DERIVED_FIELDS = {'m200c_peak': 'm200c', 'vmax_peak': 'vmax', 'mass_peak': 'mass'}

# Tracks flag_orphans and flag_merged need to build pop
POP_INPUTS = ('tracking_id', 'merging_id', 'aexp')

# Always read, because the Track methods need them: mass for the min_part mask,
# birth_id to key the scatter deviates, aexp and merging_id for above_thresh
ALWAYS_READ = ('mass', 'aexp', 'birth_id', 'merging_id')

# Every field a Track can be built with. above_thresh is not here: it is added
# by Track.flag_above_thresh.
ALL_FIELDS = (INFO_FIELDS + tuple(PART_FIELDS) + CLUMP_FIELDS + SPECIAL_FIELDS
              + tuple(DERIVED_FIELDS))

# Fields that Track.apply_lognormal_scatter accepts (positive physical values)
SCATTER_FIELDS = CLUMP_FIELDS + tuple(DERIVED_FIELDS)

# Relative tolerance on the aexp_arr bounds in Track.flag_above_thresh, so that a
# snapshot at aexp = 0.9999999 still counts as inside aexp_arr = [..., 1.0]
AEXP_RTOL = 1e-6

# Version of the .npz layout written by Track.save
SAVE_VERSION = 1


def flag_orphans(pop, tracking_id, aexp):
    """Set pop to -1 from the snapshot where tracking_id shuts off permanently."""
    tracked = tracking_id != 0
    tracked_before = np.logical_or.accumulate(tracked, axis=1)
    tracked_later = np.logical_or.accumulate(tracked[:, ::-1], axis=1)[:, ::-1]
    pop[tracked_before & ~tracked_later & (aexp > 0)] = -1


def merged_mask(merging_id):
    """True from the first to the last snapshot where merging_id is set."""
    merged = merging_id != 0
    merged_before = np.logical_or.accumulate(merged, axis=1)
    merged_later = np.logical_or.accumulate(merged[:, ::-1], axis=1)[:, ::-1]
    return merged_before & merged_later


def flag_merged(pop, merging_id, aexp):
    """Set pop to nan from the snapshot where merging_id turns on."""
    pop[merged_mask(merging_id) & (aexp > 0)] = np.nan


def _compact(resolved):
    """
    Move the resolved entries of each row to the front, in time order.

    Returns
    -------
    order : ndarray of int, shape (ngal, nsnap)
        order[i, k] is the snapshot index of the k-th resolved entry of row i
        for k < n_res[i]; the unresolved snapshots follow
    valid : ndarray of bool, shape (ngal, nsnap)
        True for the first n_res[i] entries of row i
    """
    order = np.argsort(~resolved, axis=1, kind='stable')
    n_res = resolved.sum(axis=1)
    valid = np.arange(resolved.shape[1])[None, :] < n_res[:, None]
    return order, valid


def running_peak(source, m200c, aexp, window):
    """
    Running maximum of the trailing average of source over resolved snapshots.

    A snapshot is resolved where m200c > 0 and aexp > 0. For each row, the
    trailing average over the last `window` resolved values is taken (fewer
    at the start), then its running maximum. Snapshots after the first
    resolved one carry the peak of the latest resolved snapshot; snapshots
    before it are 0.

    Parameters
    ----------
    source : ndarray, shape (ngal, nsnap)
        Field to take the peak of (mass, m200c or vmax)
    m200c, aexp : ndarray, shape (ngal, nsnap)
        Define the resolved snapshots
    window : int
        Number of resolved points in the trailing average

    Returns
    -------
    ndarray, shape (ngal, nsnap)
    """
    resolved = (m200c > 0) & (aexp > 0)
    order, valid = _compact(resolved)
    nsnap = source.shape[1]

    # Trailing sum over the last `window` resolved values, in compacted order
    vals = np.where(valid, np.take_along_axis(source, order, axis=1), 0.0)
    total = np.zeros_like(vals)
    for s in range(window):
        total[:, s:] += vals[:, :nsnap - s]
    count = np.minimum(np.arange(1, nsnap + 1), window)
    peak = np.maximum.accumulate(total / count, axis=1)

    # Map each snapshot to the latest resolved point at or before it
    nseen = np.cumsum(resolved, axis=1)
    out = np.take_along_axis(peak, np.maximum(nseen - 1, 0), axis=1)
    out[nseen == 0] = 0.0
    return out


def smooth_resolved(y, window):
    """
    Centred boxcar average over the snapshots where y > 0.

    Unresolved snapshots (y <= 0) are skipped and stay as they are; gaps are
    bridged. The window shrinks at the ends of each row. For an even window
    the extra point is on the later side.

    Parameters
    ----------
    y : ndarray, shape (ngal, nsnap)
    window : int
        Number of resolved points in the average

    Returns
    -------
    ndarray, shape (ngal, nsnap)
    """
    resolved = y > 0
    order, valid = _compact(resolved)
    nsnap = y.shape[1]
    vals = np.where(valid, np.take_along_axis(y, order, axis=1), 0.0)

    total = np.zeros_like(vals)
    count = np.zeros(vals.shape, dtype=np.int64)
    for s in range(-((window - 1) // 2), window // 2 + 1):
        # Add the neighbour s places along (later for s > 0)
        if s >= 0:
            total[:, :nsnap - s] += vals[:, s:]
            count[:, :nsnap - s] += valid[:, s:]
        else:
            total[:, -s:] += vals[:, :nsnap + s]
            count[:, -s:] += valid[:, :nsnap + s]

    smoothed = np.where(valid, total / np.maximum(count, 1), 0.0)

    # Put the smoothed values back at their snapshots; keep y where unresolved
    out = np.zeros_like(y, dtype=float)
    np.put_along_axis(out, order, smoothed, axis=1)
    return np.where(resolved, out, y)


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
        ALWAYS_READ, then the requested fields with derived fields replaced
        by their inputs, plus the inputs of pop

    Raises
    ------
    ValueError
        If a name is not in ALL_FIELDS
    """
    fields = tuple(fields)
    unknown = [f for f in fields if f not in ALL_FIELDS]
    if unknown:
        raise ValueError(f"Unknown track fields {unknown}. Valid fields: {ALL_FIELDS}")

    raw_fields = list(ALWAYS_READ)
    for f in fields:
        if f in DERIVED_FIELDS:
            # Running peaks are only defined where m200c and aexp are positive
            needed = (DERIVED_FIELDS[f], 'm200c', 'aexp')
        elif f == 'pop':
            needed = ('pop',) + POP_INPUTS
        else:
            needed = (f,)
        raw_fields.extend(n for n in needed if n not in raw_fields)

    return tuple(raw_fields)


def _as_list(fields):
    """Accept one field name or a list of them."""
    return [fields] if isinstance(fields, str) else list(fields)


def _git_commit():
    """Commit hash of this file's repository, or None."""
    try:
        return subprocess.run(
            ['git', 'rev-parse', 'HEAD'], capture_output=True, text=True, check=True,
            cwd=os.path.dirname(os.path.abspath(__file__))).stdout.strip()
    except Exception:
        return None


# =============================================================================
# CORE PARALLELIZATION FUNCTIONS
# =============================================================================

def process_snapshot(iout, ngal, ind, verbose, fields, kwargs):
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
# TRACK CLASS
# =============================================================================

class Track:
    """
    Histories of the tracked objects of one simulation run.

    Every field is an (ngal, nsnap) array, available as an attribute
    (track.vmax_peak) or by key (track['vmax_peak']). Column j is snapshot
    j + 1. Rows are not birth_id - 1 (see min_part): track.bids gives the
    birth_id of each row.

    The Track keeps an unmodified copy of the fields it was built with. The
    post-processing methods record a recipe and rebuild the public fields
    from that copy, always in this order:

        smoothing -> running peaks -> log-normal scatter -> above_thresh

    So a method replaces its earlier call instead of adding to it, smoothing
    mass, m200c or vmax rebuilds the matching *_peak field, and above_thresh
    is flagged again whenever an input changes. Public arrays are read-only;
    use .copy() to modify one.

    Build with mk_track (or Track.build), and save and load with save and
    Track.load.

    Attributes
    ----------
    fields : tuple of str
        Public fields, in the order requested at build
    ngal, nsnap : int
        Number of tracked objects and of snapshots
    bids : ndarray of int, shape (ngal,)
        birth_id of each row
    aexp_snap : ndarray, shape (nsnap,)
        Expansion factor of each snapshot (0 where the snapshot was not read)
    l_box : float
        Comoving box size [Mpc/h]
    h, npart : float, int
        Hubble parameter and number of particles (npart**(-1) is the code
        particle mass)
    n_keep : ndarray of int, shape (nsnap,)
        Number of tracks flagged per snapshot by flag_above_thresh (after
        a call to it)
    above_thresh : ndarray of int8, shape (ngal, nsnap)
        Added by flag_above_thresh
    """

    def __init__(self, raw, fields, meta, verbose=False):
        """
        Wrap arrays that were already built. Does no I/O; use mk_track or
        Track.load to get a Track.

        Parameters
        ----------
        raw : dict of str -> ndarray (ngal, nsnap)
            Unmodified fields: the public fields and their hidden inputs.
            The Track keeps these arrays and makes them read-only.
        fields : iterable of str
            Public fields (all must be in raw)
        meta : dict
            Build parameters and box properties: l_box, h, npart, max_snap,
            path, min_part, peak_window, reader_kwargs, git_commit
        verbose : bool
            Print warnings from flag_above_thresh (default: False)
        """
        self.fields = tuple(fields)
        missing = [f for f in self.fields + ALWAYS_READ if f not in raw]
        if missing:
            raise ValueError(f"raw is missing fields {missing}")

        # The Track takes the arrays over (no copy) and makes them read-only
        self._raw = {}
        for f, arr in raw.items():
            arr = np.asarray(arr)
            arr.flags.writeable = False
            self._raw[f] = arr

        self.ngal, self.nsnap = self._raw['mass'].shape
        self.meta = dict(meta)
        self.l_box = float(meta['l_box'])
        self.h = float(meta['h'])
        self.npart = int(meta['npart'])
        self.peak_window = int(meta['peak_window'])
        self.verbose = verbose

        # birth_id is 0 before the object exists, so the row maximum is the ID
        self.bids = self._raw['birth_id'].max(axis=1).astype(np.int64)
        self.aexp_snap = self._raw['aexp'].max(axis=0)

        self.reset()

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, fields, max_snap, path, ncores=1, min_part=1, peak_window=3,
              verbose=False, **reader_kwargs):
        """
        Read snapshots 1..max_snap and build a Track. This is the costly step.

        Needs a run with merger_tree=.true.. The final snapshot fixes the
        tracked objects.

        Parameters
        ----------
        fields : iterable of str
            Public fields; any name in ALL_FIELDS (DEFAULT_FIELDS is a good start)
        max_snap : int
            Final output number (outputs 1..max_snap are read)
        path : str
            Simulation directory
        ncores : int, optional
            Processes for reading snapshots in parallel (default: 1)
        min_part : int, optional
            Drop tracks whose mass never exceeds min_part particle masses
            (default: 1). Use min_part=0 for merger trees: a halo that merges
            into a dropped halo is cut off from the tree.
        peak_window : int, optional
            Trailing window of the running peaks m200c_peak, vmax_peak and
            mass_peak, in resolved snapshots (default: 3)
        verbose : bool, optional
            Print diagnostics (default: False)
        **reader_kwargs
            Passed to the ramses readers (for example backup=True)

        Returns
        -------
        Track
            With no smoothing, scatter or above_thresh. Field meanings:
            - aexp : expansion factor
            - texp : time [code units of the snapshot]
            - x, y, z, vx, vy, vz : tracer position and velocity [code units]
            - birth_id : ID of the tracked object (0 before birth)
            - tracking_id : 0 when the tracer is an orphan
            - merging_id : birth_id of the merge target (0 if not merged)
            - halo_id : halo patch of the tracer, also for orphans (0 outside
              every patch)
            - mass, mpatch, m200c, r200c, c200c, rmax : clump properties
              [code units]
            - vmax : maximum circular velocity [physical km/s]
            - peak_id : matched clump peak
            - pop : 1 central, 2 satellite, 0 no matched clump, -1
              permanently orphaned, nan merged. TEMPORARY FIX: 0 also marks
              a tree particle that shares its peak with an older live one
              (ramses2 nstep_per_tree > 1); see process_snapshot.
            - m200c_peak, vmax_peak [km/s], mass_peak : running peaks
        """
        renamed = {'snapshot': 'max_snap', 'n_cores': 'ncores', 'window_size': 'peak_window'}
        moved = {'bins': 'apply_smoothing', 'sigma': 'apply_lognormal_scatter',
                 'sigma_vmax_peak': 'apply_lognormal_scatter',
                 'seed': 'apply_lognormal_scatter', 'nthresh': 'flag_above_thresh'}
        for k in reader_kwargs:
            if k in renamed:
                raise TypeError(f"mk_track: `{k}` was renamed `{renamed[k]}`")
            if k in moved:
                raise TypeError(f"mk_track: `{k}` is now set with Track.{moved[k]}")

        fields = tuple(fields)
        raw_fields = resolve_fields(fields)
        kwargs = {'path': path, **reader_kwargs}

        # The final snapshot fixes the number of tracks
        info = ram.rd_info(max_snap, **{**kwargs, 'units': True})
        t = ram.rd_part(max_snap, prefix="tree", silent=True, **kwargs)
        ind = np.argsort(t.birth_id)
        ngal = len(ind)

        if verbose:
            print(f"Found {ngal} tracks")
            print(f"Found {np.sum(t.tracking_id == 0)} orphans")
            print(f"Found {np.sum(t.tracking_id > 0)} clumps")
            print(f"Found {np.sum(t.merging_id > 0)} merged")
            print(f"Using {ncores} cores for parallel processing")

        # ---------------------------------------------------------------------
        # Read snapshots (in parallel when ncores > 1)
        # ---------------------------------------------------------------------
        process_func = partial(process_snapshot, ngal=ngal, ind=ind, verbose=verbose,
                               fields=raw_fields, kwargs=kwargs)
        snapshot_range = range(1, max_snap + 1)
        progress = dict(total=max_snap, desc="Processing snapshots", unit="snapshot")

        if ncores > 1:
            with Pool(processes=ncores) as pool:
                results = list(tqdm(pool.imap(process_func, snapshot_range), **progress))
        else:
            results = [process_func(iout) for iout in tqdm(snapshot_range, **progress)]

        raw = {f: np.zeros((ngal, max_snap)) for f in raw_fields}
        for result in results:
            if result is not None:
                j = result['iout'] - 1
                for f in raw_fields:
                    raw[f][:, j] = result[f]

        # ---------------------------------------------------------------------
        # Drop tracks that never have more than min_part particles
        # ---------------------------------------------------------------------
        mask = np.max(raw['mass'], axis=1) > (min_part / info.npart)
        raw = {f: arr[mask] for f, arr in raw.items()}
        if verbose:
            print(f"Kept {mask.sum()} of {mask.size} tracks with min_part: {min_part}")

        # pop is -1 once permanently orphaned and nan once merged. flag_merged
        # runs last so an orphan that later merges ends as nan.
        if 'pop' in raw:
            flag_orphans(raw['pop'], raw['tracking_id'], raw['aexp'])
            flag_merged(raw['pop'], raw['merging_id'], raw['aexp'])

        # Unsmoothed running peaks
        for f, src in DERIVED_FIELDS.items():
            if f in fields:
                raw[f] = running_peak(raw[src], raw['m200c'], raw['aexp'], peak_window)

        # Comoving box size in Mpc/h (unit_l is physical, so divide by aexp)
        h = float(info.h)
        meta = dict(
            l_box=float((info.boxlen / info.aexp).to(u.Mpc).value * h),
            h=h, npart=int(info.npart), max_snap=int(max_snap), path=str(path),
            min_part=min_part, peak_window=int(peak_window),
            reader_kwargs=reader_kwargs, git_commit=_git_commit(),
        )

        if verbose:
            print("\nTrack built")
        return cls(raw, fields, meta, verbose=verbose)

    # --------------------------------------------------------------- access
    def __getitem__(self, field):
        if field not in self:
            raise KeyError(field)
        return getattr(self, field)

    def __contains__(self, field):
        return field in self.fields or (field == 'above_thresh' and self._thresh is not None)

    def keys(self):
        """Public fields, plus above_thresh once it is flagged."""
        return self.fields + (('above_thresh',) if self._thresh is not None else ())

    def __repr__(self):
        lines = [f"Track(ngal={self.ngal}, nsnap={self.nsnap}, l_box={self.l_box:.1f} Mpc/h)",
                 f"  fields: {', '.join(self.fields)}"]
        if self._smooth:
            lines.append("  smoothing: " + ", ".join(f"{f} (window {w})"
                                                    for f, w in self._smooth.items()))
        if self._scatter:
            lines.append("  scatter: " + ", ".join(f"{f} ({s} dex, seed {seed})"
                                                  for f, (s, seed) in self._scatter.items()))
        if self._thresh is not None:
            lines.append(f"  above_thresh: ranked on {self._thresh['field']}, "
                         f"n_keep {self.n_keep.min()}..{self.n_keep.max()} per snapshot")
        return "\n".join(lines)

    # ------------------------------------------------------- post-processing
    def reset(self):
        """Remove all smoothing, scatter and above_thresh."""
        self._smooth = {}
        self._scatter = {}
        self._thresh = None
        self._rebuild()

    def apply_smoothing(self, fields_to_smooth, smooth_windowsize):
        """
        Smooth fields with a centred boxcar over their resolved snapshots.

        Replaces any earlier smoothing of these fields. Snapshots where the
        field is 0 are skipped and stay 0. Smoothing mass, m200c or vmax also
        rebuilds mass_peak, m200c_peak or vmax_peak, and re-applies scatter
        and above_thresh. Mass smoothing moves mass into post-merger
        snapshots, so do not smooth for merger trees.

        Parameters
        ----------
        fields_to_smooth : str or list of str
            Fields in CLUMP_FIELDS that this Track holds (public or as an
            input of a peak field)
        smooth_windowsize : int
            Number of resolved snapshots in the window. 1 removes the smoothing.
        """
        fields = _as_list(fields_to_smooth)
        window = int(smooth_windowsize)
        if window < 1:
            raise ValueError(f"smooth_windowsize must be >= 1, got {smooth_windowsize}")
        for f in fields:
            if f not in CLUMP_FIELDS:
                raise ValueError(f"Cannot smooth {f}; smoothable fields: {CLUMP_FIELDS}")
            if f not in self._raw:
                raise ValueError(f"{f} was not built; rebuild with it in `fields`")

        for f in fields:
            if window == 1:
                self._smooth.pop(f, None)
            else:
                self._smooth[f] = window
        self._rebuild()

    def apply_lognormal_scatter(self, fields_to_scatter, sigma, seed=42):
        """
        Multiply fields by 10**(sigma * z), with z ~ N(0, 1) fixed per track.

        Replaces any earlier scatter on these fields, so a second call sets
        the scatter instead of adding to it. z depends only on seed, the
        field name and birth_id: changing sigma rescales the same deviates,
        and z does not change with min_part or max_snap. Each field gets its
        own deviates. Zeros stay zero. Scatter comes after the running peaks:
        scattering vmax does not change vmax_peak.

        Parameters
        ----------
        fields_to_scatter : str or list of str
            Public fields in SCATTER_FIELDS
        sigma : float
            Scatter in log10 of the field [dex]. 0 removes the scatter.
        seed : int, optional
            Seed of the deviates (default: 42)
        """
        fields = _as_list(fields_to_scatter)
        sigma = float(sigma)
        if sigma < 0:
            raise ValueError(f"sigma must be >= 0, got {sigma}")
        for f in fields:
            if f not in SCATTER_FIELDS:
                raise ValueError(f"Cannot scatter {f}; scatterable fields: {SCATTER_FIELDS}")
            if f not in self.fields:
                raise ValueError(f"{f} is not a field of this Track; rebuild with it in `fields`")

        for f in fields:
            if sigma == 0:
                self._scatter.pop(f, None)
            else:
                self._scatter[f] = (sigma, int(seed))
        self._rebuild()

    def flag_above_thresh(self, field_to_sham, nthresh_arr, aexp_arr=None):
        """
        Flag the tracks above a number density threshold in field_to_sham.

        At each snapshot, the n_keep non-merged tracks with the largest
        field_to_sham are flagged (orphans stay in), where n_keep = round(
        nthresh(aexp) * l_box**3). nthresh(aexp) interpolates log10(nthresh_arr)
        linearly in aexp_arr. Outside [min(aexp_arr), max(aexp_arr)] nthresh
        is 0, so nothing is flagged there; the bounds have a relative
        tolerance of AEXP_RTOL for snapshot aexp round-off. The ranking uses the
        current (smoothed, scattered) field and is redone whenever the field
        changes. Sets track.above_thresh (int8) and track.n_keep.

        Parameters
        ----------
        field_to_sham : str
            Public field to rank on, typically 'vmax_peak'
        nthresh_arr : float or array-like
            Comoving number density threshold [h^3/Mpc^3], all > 0
        aexp_arr : array-like, optional
            Expansion factors of nthresh_arr, same length. Omit for one
            constant nthresh at every snapshot.
        """
        if field_to_sham not in self.fields:
            raise ValueError(f"{field_to_sham} is not a field of this Track")
        nthresh = np.atleast_1d(np.asarray(nthresh_arr, dtype=float))
        if aexp_arr is None:
            if nthresh.size != 1:
                raise ValueError("aexp_arr is needed when nthresh_arr has more than one value")
            aexp = None
        else:
            aexp = np.atleast_1d(np.asarray(aexp_arr, dtype=float))
        if aexp is not None and (nthresh.ndim != 1 or nthresh.shape != aexp.shape):
            raise ValueError(f"nthresh_arr and aexp_arr must be 1D with one length, got "
                             f"{nthresh.shape} and {aexp.shape}")
        if np.any(nthresh <= 0):
            raise ValueError("nthresh_arr must be > 0 (it is interpolated in log10)")

        if aexp is not None:
            isort = np.argsort(aexp)
            nthresh, aexp = nthresh[isort], aexp[isort]
        self._thresh = dict(field=field_to_sham, nthresh=nthresh, aexp=aexp)
        self._rebuild()

    def nthresh_at(self, aexp):
        """
        nthresh [h^3/Mpc^3] that flag_above_thresh uses at expansion factor
        aexp: 0 outside the range of aexp_arr.
        """
        if self._thresh is None:
            raise ValueError("Call flag_above_thresh first")
        t = self._thresh
        aexp = np.asarray(aexp, dtype=float)
        if t['aexp'] is None:
            return np.full(aexp.shape, t['nthresh'][0])
        lo, hi = t['aexp'][0], t['aexp'][-1]
        inside = (aexp >= lo * (1 - AEXP_RTOL)) & (aexp <= hi * (1 + AEXP_RTOL))
        nthresh = 10**np.interp(aexp, t['aexp'], np.log10(t['nthresh']))
        return np.where(inside, nthresh, 0.0)

    def _rebuild(self):
        """Rebuild the public fields from the raw copy and the recipe."""
        cur = dict(self._raw)

        for f, window in self._smooth.items():
            cur[f] = smooth_resolved(self._raw[f], window)

        for f, src in DERIVED_FIELDS.items():
            if f in self._raw and src in self._smooth:
                cur[f] = running_peak(cur[src], cur['m200c'], cur['aexp'], self.peak_window)

        for f, (sigma, seed) in self._scatter.items():
            # One N(0, 1) deviate per possible birth_id: z_all[k] belongs to
            # birth_id k + 1. It depends only on seed, the field name and
            # birth_id, not on which rows min_part kept.
            rng = np.random.default_rng([seed, zlib.crc32(f.encode())])
            z_all = rng.standard_normal(self.bids.max(initial=0))
            z = z_all[self.bids - 1]
            cur[f] = cur[f] * 10**(sigma * z[:, None])

        for f in self.fields:
            arr = cur[f]
            arr.flags.writeable = False
            setattr(self, f, arr)

        if self._thresh is None:
            self.above_thresh = None
            self.n_keep = None
        else:
            self._flag(cur)

    def _flag(self, cur):
        """Set above_thresh and n_keep from the threshold recipe."""
        t = self._thresh
        nthresh = self.nthresh_at(self.aexp_snap)
        n_keep = np.rint(nthresh * self.l_box**3).astype(np.int64)
        n_keep[self.aexp_snap <= 0] = 0
        if self.verbose and not n_keep.any():
            print("Warning: no snapshot has aexp inside aexp_arr; nothing is flagged")

        # Merged tracks are gone, so drop them from the ranking (same mask as
        # flag_merged). Centrals, satellites and orphans all stay in.
        value = cur[t['field']]
        candidate = (cur['aexp'] > 0) & (value > 0) & ~merged_mask(cur['merging_id'])

        above = np.zeros(value.shape, dtype=np.int8)
        for j in range(self.nsnap):
            icand = np.where(candidate[:, j])[0]
            if icand.size == 0 or n_keep[j] == 0:
                continue
            if self.verbose and icand.size < n_keep[j]:
                print(f"Warning: snapshot {j + 1} has {icand.size} candidates "
                      f"< {n_keep[j]}; flagging all")
            # Rank this snapshot's candidates, largest first, and flag the top n_keep
            order = np.argsort(value[icand, j])[::-1]
            above[icand[order[:n_keep[j]]], j] = 1

        above.flags.writeable = False
        n_keep.flags.writeable = False
        self.above_thresh = above
        self.n_keep = n_keep

    # ------------------------------------------------------------ save/load
    def save(self, save_path, compress=False):
        """
        Save the raw fields and the recipe to one .npz file.

        Derived values are not stored: Track.load rebuilds them from the
        recipe. The file loads with plain np.load(save_path) too: keys
        'raw/<field>', 'recipe/thresh_nthresh', 'recipe/thresh_aexp', and
        'header' (a JSON string with the fields, build parameters and recipe).

        Parameters
        ----------
        save_path : str
            Output file; numpy adds .npz if it is missing
        compress : bool, optional
            Use np.savez_compressed (default: False)
        """
        header = dict(
            version=SAVE_VERSION,
            fields=list(self.fields),
            meta=self.meta,
            smooth=self._smooth,
            scatter={f: list(v) for f, v in self._scatter.items()},
            thresh_field=None if self._thresh is None else self._thresh['field'],
        )
        arrays = {f'raw/{f}': arr for f, arr in self._raw.items()}
        arrays['header'] = np.array(json.dumps(header, default=str))
        if self._thresh is not None:
            arrays['recipe/thresh_nthresh'] = self._thresh['nthresh']
            if self._thresh['aexp'] is not None:
                arrays['recipe/thresh_aexp'] = self._thresh['aexp']

        (np.savez_compressed if compress else np.savez)(save_path, **arrays)

    @classmethod
    def load(cls, save_path, verbose=False):
        """
        Load a Track written by save, with its smoothing, scatter and
        above_thresh applied again.

        Parameters
        ----------
        save_path : str
            .npz file from Track.save
        verbose : bool, optional
            Print warnings from flag_above_thresh (default: False)
        """
        with np.load(save_path, allow_pickle=False) as data:
            header = json.loads(str(data['header']))
            if header.get('version') != SAVE_VERSION:
                raise ValueError(f"{save_path} has save version {header.get('version')}; "
                                 f"this code reads version {SAVE_VERSION}")
            raw = {k[len('raw/'):]: data[k] for k in data.files if k.startswith('raw/')}
            thresh = None
            if header['thresh_field'] is not None:
                thresh = dict(field=header['thresh_field'],
                              nthresh=data['recipe/thresh_nthresh'],
                              aexp=(data['recipe/thresh_aexp']
                                    if 'recipe/thresh_aexp' in data.files else None))

        track = cls(raw, header['fields'], header['meta'], verbose=verbose)
        track._smooth = {f: int(w) for f, w in header['smooth'].items()}
        track._scatter = {f: (float(s), int(seed)) for f, (s, seed) in header['scatter'].items()}
        track._thresh = thresh
        track._rebuild()
        return track


def mk_track(fields, max_snap, path, ncores=1, min_part=1, peak_window=3,
             verbose=False, **reader_kwargs):
    """Build a Track from snapshots 1..max_snap. See Track.build."""
    return Track.build(fields, max_snap, path, ncores=ncores, min_part=min_part,
                       peak_window=peak_window, verbose=verbose, **reader_kwargs)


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

