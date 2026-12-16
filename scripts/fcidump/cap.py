"""Box complex-absorbing-potential (CAP) integrals in the AO basis.

    W(r) = sum_{a in x,y,z} w_a(r_a),   w_a(t) = (|t - c_a| - b_a)^2  if |t - c_a| > b_a else 0

the quadratic box CAP of Riss & Meyer (J. Phys. B 26, 4503 (1993)) that theADCcode's
subspaceCAP uses (scf_data/cap_Sajeev.f, r2capmat.f90). ADCgo adds -i*eta*W to the ADC
secular matrix and follows the resonance pole in eta (adcgo -cap).

The integrals are done semi-analytically, not on a 3D grid. W is a sum of one-dimensional
terms and a Cartesian Gaussian primitive is a product of one-dimensional factors, so

    <p|W|q> = Ix Sy Sz + Sx Iy Sz + Sx Sy Iz

with Sa the 1D overlaps and Ia the 1D integrals of w_a, both by Gauss-Legendre quadrature in
one variable. That is exact to quadrature precision for any exponent, which matters here:
the continuum-like (KBJ) functions a CAP calculation needs reach 100 bohr and more, where
atom-centred DFT grids are not converged. The primitive result is contracted with pyscf's
own decontraction matrix, and the same machinery must reproduce pyscf's overlap matrix:
that is the built-in gate (``check``), so a wrong normalisation or ordering cannot pass.
"""

import numpy

DEFAULT_PAD = 3.0  # bohr beyond the outermost nucleus, per axis


def _cart_powers(l):
    """Cartesian powers of shell l in pyscf's order (xx, xy, xz, yy, yz, zz, ...)."""
    return [(lx, ly, l - lx - ly) for lx in range(l, -1, -1) for ly in range(l - lx, -1, -1)]


def _primitives(pmol):
    """(centre, exponent, (lx, ly, lz)) for every Cartesian AO of a decontracted mol."""
    out = []
    for ib in range(pmol.nbas):
        l = pmol.bas_angular(ib)
        exps = pmol.bas_exp(ib)
        if len(exps) != 1 or pmol.bas_nctr(ib) != 1:
            raise ValueError("cap: decontracted shell is not a single primitive")
        centre = pmol.bas_coord(ib)
        for pw in _cart_powers(l):
            out.append((centre, float(exps[0]), pw))
    return out


def _legendre_panels(edges, n):
    """Gauss-Legendre nodes and weights on consecutive panels."""
    x, w = numpy.polynomial.legendre.leggauss(n)
    xs, ws = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        xs.append(0.5 * (b - a) * x + 0.5 * (b + a))
        ws.append(0.5 * (b - a) * w)
    return numpy.concatenate(xs), numpy.concatenate(ws)


def _axis_grid(lo, hi, breaks, n=48, first=0.05, ratio=1.35):
    """A 1D quadrature over [lo, hi]: geometric panels growing away from every break point
    (the nuclei and the box edges, where the integrand has structure)."""
    pts = sorted(set([lo, hi] + [b for b in breaks if lo < b < hi]))
    edges = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        # panels growing from both ends of [a, b] towards its middle
        mid = 0.5 * (a + b)
        left, h, t = [], first, a
        while t + h < mid:
            t += h
            left.append(t)
            h *= ratio
        right = [a + b - v for v in left][::-1]
        edges.extend(left + [mid] + right + [b])
    return _legendre_panels(numpy.array(edges), n)


def box_from_geometry(mol, pad=DEFAULT_PAD, centre=None):
    """Box centre and half-lengths: the real nuclei's extent about the centre of nuclear
    charge, plus ``pad`` bohr per axis. Ghost centres (zero charge) do not count."""
    z = mol.atom_charges().astype(float)
    r = mol.atom_coords()
    real = z > 0
    if not real.any():
        raise ValueError("cap: no real atoms")
    if centre is None:
        centre = (z[real, None] * r[real]).sum(axis=0) / z[real].sum()
    centre = numpy.asarray(centre, dtype=float)
    half = numpy.abs(r[real] - centre).max(axis=0) + pad
    return centre, half


def box_cap_ao(mol, half, centre, check=1e-8):
    """The AO matrix of the box CAP with half-lengths ``half`` about ``centre`` (bohr).

    Returns (W, info). ``check`` is the tolerance on reproducing pyscf's AO overlap with
    the same primitives, quadrature and contraction; exceeding it raises.
    """
    half = numpy.asarray(half, dtype=float)
    centre = numpy.asarray(centre, dtype=float)
    pmol, ctr = mol.decontract_basis(to_cart=True, aggregate=True)
    ctr = numpy.asarray(ctr)
    prims = _primitives(pmol)
    npr = len(prims)
    if ctr.shape[0] != npr:
        raise ValueError(f"cap: {npr} primitives but contraction has {ctr.shape[0]} rows")

    amin = min(p[1] for p in prims)
    coords = mol.atom_coords()
    s1 = [None] * 3   # 1D overlaps
    i1 = [None] * 3   # 1D CAP integrals
    for ax in range(3):
        # far enough that the most diffuse primitive is below 1e-20 of its peak
        reach = numpy.sqrt(46.0 / amin) + 10.0
        lo = min(coords[:, ax].min(), centre[ax] - half[ax]) - reach
        hi = max(coords[:, ax].max(), centre[ax] + half[ax]) + reach
        breaks = list(coords[:, ax]) + [centre[ax] - half[ax], centre[ax] + half[ax]]
        t, w = _axis_grid(lo, hi, breaks)
        f = numpy.empty((npr, t.size))
        for k, (c, a, pw) in enumerate(prims):
            d = t - c[ax]
            f[k] = d ** pw[ax] * numpy.exp(-a * d * d)
        over = numpy.abs(t - centre[ax]) - half[ax]
        cap = numpy.where(over > 0, over * over, 0.0)
        s1[ax] = (f * w) @ f.T
        i1[ax] = (f * (w * cap)) @ f.T

    s_raw = s1[0] * s1[1] * s1[2]
    # pyscf's primitives are normalised; the 1D factors above are not
    norm = 1.0 / numpy.sqrt(numpy.diag(s_raw))
    s_ref = pmol.intor("int1e_ovlp_cart")
    norm *= numpy.sqrt(numpy.diag(s_ref))
    scale = numpy.outer(norm, norm)
    w_raw = i1[0] * s1[1] * s1[2] + s1[0] * i1[1] * s1[2] + s1[0] * s1[1] * i1[2]

    s_ao = ctr.T @ (s_raw * scale) @ ctr
    w_ao = ctr.T @ (w_raw * scale) @ ctr
    err = float(numpy.abs(s_ao - mol.intor("int1e_ovlp")).max())
    if err > check:
        raise ValueError(f"cap: the CAP quadrature reproduces the AO overlap only to {err:.2e} "
                         f"(tolerance {check:.0e}); the CAP integrals are not trustworthy")
    w_ao = 0.5 * (w_ao + w_ao.T)
    info = {"overlap_check": err, "min_exponent": amin, "primitives": npr}
    return w_ao, info


def cap_keys(mol, pad=DEFAULT_PAD, box=None, centre=None):
    """Sidecar keys for the box CAP: cap_ao (nAO x nAO), cap_box, cap_centre (bohr)."""
    c, half = box_from_geometry(mol, pad=pad, centre=centre)
    if box is not None:
        half = numpy.asarray(box, dtype=float)
        if half.shape != (3,) or (half <= 0).any():
            raise ValueError("cap: box wants three positive half-lengths in bohr")
    w_ao, info = box_cap_ao(mol, half, c)
    return {
        "cap_ao": [[float(x) for x in row] for row in w_ao],
        "cap_box": [float(x) for x in half],
        "cap_centre": [float(x) for x in c],
        "cap_overlap_check": info["overlap_check"],
    }
