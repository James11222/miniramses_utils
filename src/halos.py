import math

import numpy as np
from scipy.special import lambertw

import ramses as ram

# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
# constants
# - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
NBIN = 100                       # number of radial bins of a PHEW profile (amr_parameters.f90)
N_POINT = 100                    # clumps with fewer bound particles are point masses
C_FLOOR = 0.13                   # c200c below this is the non-converged bisection floor (0.1269)
C0 = float(np.float32(2.1626))   # x = r/r_s of the NFW vmax; float32 like the Fortran literal
C_LOW = float(np.float32(0.1))   # lower end of the small-root bisection in halo_mass_def


class HaloCat:
    """
    This is the class for RAMSES halo catalog.
    """
    def __init__(self):
        """
        This function initialize the halo catalog. We define the center of
        the halo as the position of the most massive clump in the halo.
        """
        # HALO ID
        self.halo = np.empty(shape=(0),dtype=int)

        # NUMBER OF PARTICLES / CELLS
        self.ncell = np.empty(shape=(0),dtype=int) # number of cells in the halo patch
        self.npart = np.empty(shape=(0),dtype=int) # number of bound particles in the halo patch (all clumps)
        self.nsub = np.empty(shape=(0),dtype=int) # number of subhalos (clumps other than the central)

        # POSITION
        self.x = np.empty(shape=(0))
        self.y = np.empty(shape=(0))
        self.z = np.empty(shape=(0))

        #VELOCITY
        self.u = np.empty(shape=(0))
        self.v = np.empty(shape=(0))
        self.w = np.empty(shape=(0))

        # MASS
        self.mpatch = np.empty(shape=(0)) # total mass in the halo patch
        self.mass_excl = np.empty(shape=(0)) # bound mass of the central (excluding substructure)
        self.mass_incl = np.empty(shape=(0)) # total bound mass in the halo patch (including substructure)
        self.mfuzz = np.empty(shape=(0)) # unbound mass in the halo patch: mpatch - mass_incl, clipped at 0

        # DENSITY INFO (of the whole halo patch)
        self.dmax = np.empty(shape=(0))
        self.dmin = np.empty(shape=(0))
        self.dsad = np.empty(shape=(0))
        self.dave = np.empty(shape=(0))

        # HALO PROFILE RECONSTRUCTION - EXCLUSIVE (no substructure): the central's catalogue values,
        # or with fuzz=True the central's own NFW plus the fuzz through halo_mass_def
        self.vmax_excl = np.empty(shape=(0))
        self.rmax_excl = np.empty(shape=(0))
        self.c200c_excl = np.empty(shape=(0))
        self.r200c_excl = np.empty(shape=(0))
        self.m200c_excl = np.empty(shape=(0))

        # HALO PROFILE RECONSTRUCTION - INCLUSIVE (with substructure, plus the fuzz with fuzz=True)
        self.vmax_incl = np.empty(shape=(0))
        self.rmax_incl = np.empty(shape=(0))
        self.c200c_incl = np.empty(shape=(0))
        self.r200c_incl = np.empty(shape=(0))
        self.m200c_incl = np.empty(shape=(0))


def halo_mass_def(mbin, rad, G, d200c):
    """
    Port of halo_mass_def (ramses2/clump/output_clump.f90): SO properties from binned profiles,
    for many profiles at once. Same steps as the Fortran loop, done as array operations.

    Parameters
    ----------
    mbin : np.ndarray
        Enclosed mass, shape (n, nbin): row k is M(<r_i) at r_i = i * dr_k, i = 1..nbin,
        dr_k = 2 rad[k] / nbin (code units).
    rad : np.ndarray
        Half the outer radius of each profile, shape (n,).
    G : float
        Gravitational constant in code units (info.G).
    d200c : float
        200 rho_c in units of the mean density.

    Returns
    -------
    r200c, m200c, c200c, rmax, vmax : np.ndarray
        One value per profile. vmax is max(vmax of the profile, v200c), the value used for c200c.

    Authors: James Sunseri (Princeton University)
    """
    mbin = np.asarray(mbin, dtype=float)
    rad = np.asarray(rad, dtype=float)
    n, nbin = mbin.shape
    rows = np.arange(n)
    ii = np.arange(1, nbin + 1)                 # 1-based bin index, as in the Fortran loop
    rbin = ii * (2.0 * rad / nbin)[:, None]
    nz = mbin != 0
    with np.errstate(divide='ignore', invalid='ignore'):
        delta = mbin / (4.0 / 3.0 * math.pi * rbin**3)

    # densest bin: first maximum over the non-empty bins (bin 1 if none is positive)
    imax = np.argmax(np.where(nz, delta, 0.0), axis=1) + 1

    # bins the outward walk visits: non-empty, from the densest bin on
    walked = nz & (ii >= imax[:, None])

    # vmax, rmax: first maximum of vcirc over the walked bins (strict >, starting from 0)
    vcirc = np.where(walked, np.sqrt(G * np.where(walked, mbin, 0.0) / rbin), 0.0)
    jv = np.argmax(vcirc, axis=1)
    vmax = vcirc[rows, jv]
    rmax = np.where(vmax > 0, rbin[rows, jv], 0.0)

    # deltaold: delta of the previous walked bin (0 if none). last[k, j] is the last walked bin <= j
    last = np.maximum.accumulate(np.where(walked, np.arange(nbin), -1), axis=1)
    prev = np.concatenate([np.full((n, 1), -1), last[:, :-1]], axis=1)
    deltaold = np.where(prev >= 0, delta[rows[:, None], np.maximum(prev, 0)], 0.0)

    with np.errstate(divide='ignore', invalid='ignore'):
        # first walked bin with delta <= d200c: power-law interpolation back into the previous bin
        cross = walked & (delta <= d200c)
        crossed = cross.any(axis=1)
        jc = np.argmax(cross, axis=1)
        dc, dco, rc, ic = delta[rows, jc], deltaold[rows, jc], rbin[rows, jc], jc + 1
        alpha = np.log(d200c / dc) / np.log(dco / dc)
        r_in = np.where(dco > 0, rc * ((ic - 1) / ic)**alpha, rc)

        # never crossed: extrapolate the last two walked bins (this is what blows up for flat profiles)
        jl = np.maximum(last[:, -1], 0)
        dl = np.where(last[:, -1] >= 0, delta[rows, jl], 0.0)
        dlo = np.where(last[:, -1] >= 0, deltaold[rows, jl], 0.0)
        alpha = np.log(d200c / dl) / np.log(dlo / dl)
        r_out = 2.0 * rad * ((nbin - 1) / nbin)**alpha
    r200c = np.where(crossed, r_in, np.where(dl > d200c, r_out, 0.0))

    # the scalar version raised (log of 0, division by v200c = 0) on these profiles
    assert np.all(np.isfinite(r200c) & (r200c > 0)), "halo_mass_def: profile with no usable r200c"

    # v200c and the vmax actually used
    v200c = np.sqrt(G * 4.0 * math.pi / 3.0 * d200c * r200c**2)
    vmax = np.maximum(vmax, v200c)
    const = np.minimum(vmax**2 / v200c**2, 4.0) * C0 / (math.log1p(C0) - C0 / (1.0 + C0))

    def bisect(lo, hi, large):
        # one bisection per profile; a profile stops on the same iteration as the scalar loop
        cl, cr = np.full(n, lo), np.full(n, hi)
        c, err = np.zeros(n), np.ones(n)
        for _ in range(100):
            act = np.abs(err) > 1e-3
            if not act.any():
                break
            c[act] = 0.5 * (cl[act] + cr[act])
            ca = c[act]
            err[act] = ca / (np.log1p(ca) - ca / (1.0 + ca)) - const[act]
            # large root: c / mu(c) increases with c, so err > 0 means c is too big. Small root: too small
            too_big = act & ((err > 0) if large else (err <= 0))
            cr = np.where(too_big, c, cr)
            cl = np.where(act & ~too_big, c, cl)
        return c

    # large root and small root of c / mu(c) = const
    cmax = bisect(C0, 100.0, True)
    cmin = bisect(C_LOW, C0, False)

    # rmax outside r200c means the small root
    c200c = np.where(rmax > r200c, cmin, cmax)
    m200c = 4.0 / 3.0 * math.pi * d200c * r200c**3
    return r200c, m200c, c200c, rmax, vmax


# scalar version, one profile per call (replaced by the vectorized halo_mass_def above)
# def halo_mass_def(mbin, rad, G, d200c):
#     """
#     Port of halo_mass_def (ramses2/clump/output_clump.f90): SO properties from a binned profile.
#
#     Parameters
#     ----------
#     mbin : np.ndarray
#         Enclosed mass inside r_i = i * dr, i = 1..nbin, dr = 2 rad / nbin (code units).
#     rad : float
#         Half the outer radius of the profile.
#     G : float
#         Gravitational constant in code units (info.G).
#     d200c : float
#         200 rho_c in units of the mean density.
#
#     Returns
#     -------
#     r200c, m200c, c200c, rmax, vmax : float
#         vmax is max(vmax of the profile, v200c), the value used for c200c.
#
#     Authors: James Sunseri (Princeton University)
#     """
#     # plain Python floats and the math module: numpy scalars are ~10x slower in these loops
#     mbin = np.asarray(mbin, dtype=float).tolist()
#     nbin = len(mbin)
#     dr = 2.0 * rad / nbin
#
#     # find the densest bin
#     deltamax = 0.0
#     imax = 1
#     for i in range(1, nbin + 1):
#         if mbin[i - 1] == 0:
#             continue
#         delta = mbin[i - 1] / (4.0 / 3.0 * math.pi * (i * dr)**3)
#         if delta > deltamax:
#             deltamax = delta
#             imax = i
#
#     # walk outwards from the densest bin: vmax, rmax and the first crossing of 200 rho_c
#     vmax = 0.0
#     r200c = 0.0
#     rmax = 0.0
#     delta = 0.0
#     deltaold = 0.0
#     for i in range(imax, nbin + 1):
#         if mbin[i - 1] == 0:
#             continue
#         rbin = i * dr
#         vcirc = math.sqrt(G * mbin[i - 1] / rbin)
#         if vcirc > vmax:
#             vmax = vcirc
#             rmax = rbin
#         deltaold = delta
#         delta = mbin[i - 1] / (4.0 / 3.0 * math.pi * rbin**3)
#         if delta <= d200c and r200c == 0:
#             # power-law interpolation back into the previous bin
#             if deltaold > 0:
#                 alpha = math.log(d200c / delta) / math.log(deltaold / delta)
#                 r200c = rbin * ((i - 1) / i)**alpha
#             else:
#                 r200c = rbin
#
#     # never crossed: extrapolate the last two bins (this is what blows up for flat profiles)
#     if delta > d200c and r200c == 0:
#         alpha = math.log(d200c / delta) / math.log(deltaold / delta)
#         r200c = 2.0 * rad * ((nbin - 1) / nbin)**alpha
#
#     # v200c and the vmax actually used
#     v200c = math.sqrt(G * 4.0 * math.pi / 3.0 * d200c * r200c**2)
#     vmax = max(vmax, v200c)
#     const = min(vmax**2 / v200c**2, 4.0) * C0 / (math.log1p(C0) - C0 / (1.0 + C0))
#
#     # large root of c / mu(c) = const
#     cl, cr, err, it = C0, 100.0, 1.0, 0
#     while abs(err) > 1e-3 and it < 100:
#         c = 0.5 * (cl + cr)
#         err = c / (math.log1p(c) - c / (1.0 + c)) - const
#         if err > 0:
#             cr = c
#         else:
#             cl = c
#         it += 1
#     cmax = c
#
#     # small root
#     cl, cr, err, it = C_LOW, C0, 1.0, 0
#     while abs(err) > 1e-3 and it < 100:
#         c = 0.5 * (cl + cr)
#         err = c / (math.log1p(c) - c / (1.0 + c)) - const
#         if err > 0:
#             cl = c
#         else:
#             cr = c
#         it += 1
#     cmin = c
#
#     # rmax outside r200c means the small root
#     c200c = cmin if rmax > r200c else cmax
#     m200c = 4.0 / 3.0 * math.pi * d200c * r200c**3
#     return r200c, m200c, c200c, rmax, vmax


def _assign_subhalos(cat):
    """
    Group the clumps of the catalogue by halo patch (same `halo` id).

    Parameters
    ----------
    cat : ClumpCat
        Clump catalogue from ramses.rd_clump.

    Returns
    -------
    central : np.ndarray
        Catalogue row of the central (most massive clump) of each halo, sorted by halo id.
    root : np.ndarray
        Catalogue row of the root (densest clump, index == halo) of each halo, same order.
    members : list of np.ndarray
        Catalogue rows of all the clumps of each halo, central first, same order.

    Authors: James Sunseri (Princeton University)
    """
    # sort the clumps by halo id, and by decreasing mass inside each halo (as is_most_massive in rd_clump)
    order = np.lexsort((-cat.mass, cat.halo))

    # first sorted position of each halo id: the central. Cut the sorted rows there, one array per halo
    halo_id, first = np.unique(cat.halo[order], return_index=True)
    central = order[first]
    members = np.split(order, first[1:])

    # root of each halo, sorted by halo id
    root = np.flatnonzero(cat.is_most_dense)
    root = root[np.argsort(cat.halo[root])]

    assert np.all(cat.is_most_massive[central]), "central is not the is_most_massive clump"
    assert np.array_equal(cat.halo[root], halo_id), "a halo has no root clump"
    return central, root, members


def _construct_inclusive_mass_profile(cat, rows, point, rt, halo_rad, boxlen, m_fuzz=0.0, r_core=0.3):
    """
    Binned mass profile M(<r) around the central of one halo, on the grid of halo_mass_def.

    Every clump in `rows` is a point mass or an NFW cut at r_t, so each carries its bound mass.
    The central's NFW is concentric; every other clump is shifted to the central. All the clumps
    of the halo give the inclusive profile; the central alone (rows = [central]) the exclusive one.
    The fuzz (the unbound mass of the patch) is a cored isothermal sphere around the central,
    rho_fuzz ~ 1 / (1 + (r / r_c)^2) with r_c = r_core halo_rad, cut at halo_rad, so
    M_fuzz(<r) = m_fuzz g(min(r, halo_rad) / r_c) / g(halo_rad / r_c), g(x) = x - arctan(x).

    Parameters
    ----------
    cat : ClumpCat
        Clump catalogue from ramses.rd_clump.
    rows : np.ndarray
        Catalogue rows of the clumps of the profile, central first: all the clumps of the halo for
        the inclusive profile, the central alone for the exclusive one.
    point : np.ndarray
        True for the clumps that are point masses (one value per catalogue row).
    rt : np.ndarray
        NFW cut-off radius, NaN for point masses (one value per catalogue row).
    halo_rad : float
        PHEW radius of the whole halo patch, the root's rtidal (code units). The profile goes out
        to 2 halo_rad.
    boxlen : float
        Box size, for periodic distances.
    m_fuzz : float, optional
        Unbound mass of the halo patch, all of it inside halo_rad (code units).
        Default 0: bound mass only.
    r_core : float, optional
        Core radius of the fuzz in units of halo_rad (default 0.3).

    Returns
    -------
    np.ndarray
        Enclosed mass inside r_i = i * 2 halo_rad / NBIN, i = 1..NBIN.

    Authors: James Sunseri (Princeton University)
    """
    # radial grid
    r = np.arange(1, NBIN + 1) * (2.0 * halo_rad / NBIN)

    # periodic distance of every clump to the central
    c = rows[0]
    dx = (cat.x[rows] - cat.x[c] + 0.5 * boxlen) % boxlen - 0.5 * boxlen
    dy = (cat.y[rows] - cat.y[c] + 0.5 * boxlen) % boxlen - 0.5 * boxlen
    dz = (cat.z[rows] - cat.z[c] + 0.5 * boxlen) % boxlen - 0.5 * boxlen
    d = np.sqrt(dx**2 + dy**2 + dz**2)
    assert np.all(d[1:] > 0.0), f"two clumps of halo {cat.halo[c]} sit at the same position"

    # central's own NFW ( ram._f is the NFW mass function f(x) )
    mbin = cat.mass[c] * ram._f(np.minimum(r, rt[c]) / cat.rs[c]) / ram._f(rt[c] / cat.rs[c])

    # every other clump, at distance d from the central
    for k, dk in zip(rows[1:], d[1:]):

        # point mass: all of its mass is inside r >= d
        if point[k]:
            mbin += cat.mass[k] * (r >= dk)
            continue

        # NFW: NBIN thin shells out to r_t, or to d + 2 halo_rad (shells further out never reach the grid)
        edges = np.linspace(0.0, min(rt[k], dk + r[-1]), NBIN + 1)
        dm = np.diff(cat.mass[k] * ram._f(edges / cat.rs[k]) / ram._f(rt[k] / cat.rs[k]))
        s = 0.5 * (edges[1:] + edges[:-1])

        # a shell of radius s at distance d has a fraction (r^2 - (d - s)^2) / (4 d s) of its mass
        # inside r, between 0 and 1. frac[i, j] is for radius r[i] and shell j; sum over the shells
        frac = np.clip((r[:, None]**2 - (dk - s)**2) / (4.0 * dk * s), 0.0, 1.0)
        mbin += frac @ dm

    # fuzz: cored isothermal sphere, rho ~ 1 / (1 + x^2), x = r / r_c, cut at halo_rad. Its enclosed
    # mass grows as x - arctan(x) (uniform, ~ x^3 / 3, inside r_c); normalised to m_fuzz at halo_rad
    x = np.minimum(r, halo_rad) / (r_core * halo_rad)
    x_out = 1.0 / r_core
    mbin += m_fuzz * (x - np.arctan(x)) / (x_out - np.arctan(x_out))
    return mbin


def rd_halo(nout,**kwargs):
    """
    This function reads and compiles data from the clump catalogue to
    make a reconstructed inclusive halo catalogue. The center of any halo
    is the position of the most massive clump in the halo. In RAMSES we build the hierarchy
    through relative density between clumps so the root clump in the halo patch is
    the densest peak in the halo patch. The most massive and densest clumps are not always
    the same clump and can lead to catastrophic discrepancies in clusters.

    The inclusive profile sums every clump of the halo patch around the central: an NFW cut
    where it encloses the clump's bound mass, or a point mass if the clump has fewer than
    N_POINT particles or an unusable r200c, c200c. It is binned like PHEW, out to twice the
    root's tidal radius (the PHEW radius of the whole patch), and goes through halo_mass_def.
    With fuzz=False (default) the exclusive values are the central's catalogue values.
    With fuzz=True the unbound mass of the patch, mpatch - mass_incl clipped at 0, is added as a
    cored isothermal sphere around the central, rho ~ 1 / (1 + (r / r_c)^2) with r_c = r_core
    times the root's tidal radius, cut at that radius. It goes into the inclusive profile and into
    an exclusive one (the central's own NFW plus the same fuzz, on the same grid), and both go
    through halo_mass_def. Every halo then needs a profile, those without subhalos too (their
    exclusive and inclusive values are equal). Against all the particles of the patch, for centrals
    with N200 >= 500 at z = 0 in the four boxes (r_core = 0.3), the inclusive M200c is off by a
    median of +0.1 to +1.3% and c200c by 0 to -2% (16-84% in c: -6/+2% in L75 to -11/+5% in L1000).

    Args:
        nout: output file number

        kwargs: optional arguments, including:
            backup: whether to read from backup directory (default: False)
            center: center of the region to read (default: None)
            radius: radius of the region to read (default: None)
            path: path to the output directory (default: "./")
            silent: whether to suppress output (default: False)
            fuzz: whether to add the unbound patch mass to the inclusive and exclusive profiles (default: False)
            r_core: core radius of the fuzz, in units of the root's tidal radius (default: 0.3)

    Returns:
        A RAMSES halo catalog with all halo properties. The inclusive values (and with
        fuzz=True the exclusive ones too) are NaN when the central is a point mass.

    Authors: James Sunseri (Princeton University)
    """
    backup = kwargs.get("backup",False)
    center = kwargs.get("center")
    radius = kwargs.get("radius")
    path = kwargs.get("path","./")
    silent = kwargs.get("silent",False)
    fuzz = kwargs.get("fuzz",False)
    r_core = kwargs.get("r_core",0.3)

    info = ram.rd_info(nout,path=path,backup=backup)
    boxlen = info.boxlen

    # 200 times the critical density (as in rd_clump)
    omega_mz = info.omega_m * info.aexp**(-3) / (info.omega_m * info.aexp**(-3) + info.omega_l)
    d200c = 200 / omega_mz

    # load the exclusive clump catalogue, without the halos whose root clump is missing
    cat = ram.rd_clump(nout,path=path,backup=backup,silent=silent)
    keep = np.isin(cat.halo, cat.index[cat.is_most_dense])
    for attr, value in cat.__dict__.items():
        setattr(cat, attr, value[keep])

    # group the clumps by halo
    central, root, members = _assign_subhalos(cat)
    ihalo = np.searchsorted(cat.halo[central], cat.halo)   # halo of every clump, for sums over a halo

    # - - - - - - - -
    # halo properties from the clump catalogue
    # - - - - - - - -
    halo = HaloCat()
    halo.halo = cat.halo[central]

    # the root's patch is nested: its ncell, mpatch and densities are those of the whole halo patch
    halo.ncell = cat.ncell[root]
    halo.npart = np.bincount(ihalo, weights=cat.npart).astype(int)
    halo.nsub = np.bincount(ihalo) - 1

    halo.x = cat.x[central]
    halo.y = cat.y[central]
    halo.z = cat.z[central]
    halo.u = cat.u[central]
    halo.v = cat.v[central]
    halo.w = cat.w[central]

    halo.mpatch = cat.mpatch[root]
    halo.mass_excl = cat.mass[central]
    halo.mass_incl = np.bincount(ihalo, weights=cat.mass)

    # unbound mass of the patch. mpatch comes out below the bound mass for some halos (13% of those
    # with < 100 bound particles, <= 0.1% above 1000), so clip at 0
    halo.mfuzz = np.maximum(halo.mpatch - halo.mass_incl, 0.0)

    halo.dmax = cat.dmax[root]
    halo.dmin = cat.dmin[root]
    halo.dsad = cat.dsad[root]
    halo.dave = cat.dave[root]

    # exclusive: the central's catalogue values (replaced below by central + fuzz when fuzz=True)
    halo.vmax_excl = cat.vmax[central]
    halo.rmax_excl = cat.rmax[central]
    halo.c200c_excl = cat.c200c[central]
    halo.r200c_excl = cat.r200c[central]
    halo.m200c_excl = cat.m200c[central]

    # - - - - - - - -
    # clump components of the inclusive profile
    # - - - - - - - -
    # point mass: too few particles, r200c extrapolated (M200c > bound mass) or c200c at the bisection floor
    point = (cat.npart < N_POINT) | (cat.m200c > cat.mass) | (cat.c200c < C_FLOOR)

    # NFW cut at r_t where it encloses the bound mass: mu(r_t / r_s) = y, solved with Lambert W
    has_shape = ~point
    y = ram._f(cat.c200c[has_shape]) * cat.mass[has_shape] / cat.m200c[has_shape]
    rt = np.full(cat.index.size, np.nan)
    rt[has_shape] = cat.rs[has_shape] * (-1.0 / lambertw(-np.exp(-1.0 - y)).real - 1.0)

    # - - - - - - - -
    # inclusive profile
    # - - - - - - - -
    # no subhalos and no fuzz: inclusive = exclusive. Central is a point mass: no profile, NaN
    lone = (halo.nsub == 0) & ~point[central] & (not fuzz)
    halo.vmax_incl = np.where(lone, halo.vmax_excl, np.nan)
    halo.rmax_incl = np.where(lone, halo.rmax_excl, np.nan)
    halo.c200c_incl = np.where(lone, halo.c200c_excl, np.nan)
    halo.r200c_incl = np.where(lone, halo.r200c_excl, np.nan)
    halo.m200c_incl = np.where(lone, halo.m200c_excl, np.nan)

    # all others: profile of all clumps (and the fuzz) out to twice the root's tidal radius
    todo = np.flatnonzero(~lone & ~point[central])
    halo_rad = cat.rtidal[root[todo]]
    mbin = np.empty((todo.size, NBIN))
    for j, i in enumerate(todo):
        m_fuzz = halo.mfuzz[i] if fuzz else 0.0
        mbin[j] = _construct_inclusive_mass_profile(cat, members[i], point, rt, halo_rad[j], boxlen, m_fuzz,
                                                    r_core=r_core)

    # SO properties of all the profiles at once
    r200c, m200c, c200c, rmax, vmax = halo_mass_def(mbin, halo_rad, info.G, d200c)
    halo.vmax_incl[todo] = vmax
    halo.rmax_incl[todo] = rmax
    halo.c200c_incl[todo] = c200c
    halo.r200c_incl[todo] = r200c
    halo.m200c_incl[todo] = m200c

    # - - - - - - - -
    # exclusive profile with fuzz: the central's own NFW plus the fuzz, on the same grid
    # - - - - - - - -
    # without fuzz, *_excl stay the catalogue values set above. With fuzz, a halo without subhalos
    # has the same profile both ways, so start from the inclusive values (NaN for point-mass centrals)
    if fuzz:
        halo.vmax_excl = halo.vmax_incl.copy()
        halo.rmax_excl = halo.rmax_incl.copy()
        halo.c200c_excl = halo.c200c_incl.copy()
        halo.r200c_excl = halo.r200c_incl.copy()
        halo.m200c_excl = halo.m200c_incl.copy()

        # halos with subhalos: profile of the central alone (rows = [central]) plus the same fuzz
        sub = np.flatnonzero(halo.nsub[todo] > 0)      # positions in todo
        mbin_excl = np.empty((sub.size, NBIN))
        for j, k in enumerate(sub):
            i = todo[k]
            mbin_excl[j] = _construct_inclusive_mass_profile(cat, members[i][:1], point, rt, halo_rad[k],
                                                             boxlen, halo.mfuzz[i], r_core=r_core)

        # SO properties of all the profiles at once
        r200c, m200c, c200c, rmax, vmax = halo_mass_def(mbin_excl, halo_rad[sub], info.G, d200c)
        halo.vmax_excl[todo[sub]] = vmax
        halo.rmax_excl[todo[sub]] = rmax
        halo.c200c_excl[todo[sub]] = c200c
        halo.r200c_excl[todo[sub]] = r200c
        halo.m200c_excl[todo[sub]] = m200c

    # Filtering halos
    if ( not (center is None)  and not (radius is None) ):

        # Periodic boundaries
        halo.x = (halo.x - center[0] + boxlen/2) % boxlen - boxlen/2 + center[0]
        halo.y = (halo.y - center[1] + boxlen/2) % boxlen - boxlen/2 + center[1]
        halo.z = (halo.z - center[2] + boxlen/2) % boxlen - boxlen/2 + center[2]

        r = np.sqrt((halo.x-center[0])**2+(halo.y-center[1])**2+(halo.z-center[2])**2)

        for attr, value in halo.__dict__.items():
            setattr(halo, attr, value[r < radius])

    if silent==False:
        txt = "Found "+str(len(halo.halo))+" halos"
        print(txt)
    return halo
