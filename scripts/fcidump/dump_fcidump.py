#!/usr/bin/env python
"""Generalized FCIDUMP generator for ADCgo: any basis + any z-matrix.

This is the ADCgo analogue of theADCcode's GAMESS-UK front-end. Given a geometry
(GAMESS-UK z-matrix / .xyz / Cartesian), a basis (a GAMESS-UK basis file *or* a
named pyscf basis), and an optional frozen-core/active selection, it runs RHF in
pyscf and writes:

  * a Molpro-format FCIDUMP (MO integrals) with 1-based GAMESS-UK ORBSYM, and
  * the C/S sidecar (for ADCgo's atom-resolved two-hole populations), and
  * a small provenance manifest.

Configuration comes from either a sectioned input file (``--input dump.in``, see
adcgo_input.py) or plain CLI flags. Run with the adcgo conda env:

    /home/leia/miniconda3/envs/adcgo/bin/python scripts/fcidump/dump_fcidump.py --input dump.in
    /home/leia/miniconda3/envs/adcgo/bin/python scripts/fcidump/dump_fcidump.py \
        --zmat _zmatrix.dat --basis-file _basisset.dat --cartesian \
        --active "2 to 30" --gate -76.0498071428 --fcidump out.fcidump

Delegating integrals to pyscf keeps ADCgo's "FCIDUMP is the single ingestion path"
contract intact; the ``adcgo`` binary is unchanged.
"""

import argparse
import os
import sys

from pyscf import gto, scf, mp, mcscf
from pyscf.tools import fcidump

import gamess_zmat
import gamess_basis
import orbital_select
import fcidump_common
from adcgo_input import Config, parse_input_file
from gamess_orbsym import gamess_orbsym, rewrite_fcidump_orbsym

# pyscf FCIDUMP writer settings, matched to the existing gen_*.py scripts so
# regenerated dumps stay byte-compatible with the committed testdata.
_TOL = 1e-18
_FLOAT_FMT = "% .17g"


def build_mol(cfg):
    """Build the pyscf Mole from a Config's geometry + basis."""
    atoms, unit = gamess_zmat.read_geometry(cfg.resolve(cfg.geom_file))
    if cfg.unit:
        unit = cfg.unit
    if cfg.basis_file:
        basis = gamess_basis.load_gamess_basis(cfg.resolve(cfg.basis_file))
    else:
        basis = cfg.basis_name
    if cfg.ghost:
        atoms, basis = _apply_ghosts(atoms, basis, cfg.ghost)
    if cfg.ghost_sites:
        atoms, basis = _add_ghost_sites(atoms, basis, cfg, unit)
    return gto.M(atom=atoms, basis=basis, charge=cfg.charge, spin=cfg.spin,
                 cart=cfg.cartesian, symmetry=cfg.symmetry, unit=unit)


def _add_ghost_sites(atoms, basis, cfg, unit):
    """Append the &ghost_sites basis-only centres (continuum / Rydberg sets).

    Unlike `ghost`, which turns existing atoms into counterpoise ghosts, these are
    extra centres with their own basis (KBJ continuum exponents or a named basis taken
    from an element). Site n becomes pyscf dummy "X<n>", which carries no nuclear
    charge; the sidecar names it by its &ghost_sites label.
    """
    import orbitals  # the localized-basis module beside this script (loads pyscf lazily)
    if not isinstance(basis, dict):
        basis = {sym: basis for sym, _ in atoms}
    else:
        basis = dict(basis)
    scale = 1.0
    if cfg.ghost_unit != (unit or "angstrom").lower():
        # site coordinates are converted into the geometry's unit
        bohr = 0.52917721092
        scale = 1.0 / bohr if cfg.ghost_unit == "angstrom" else bohr
    out = list(atoms)
    for n, g in enumerate(cfg.ghost_sites, start=1):
        label = f"X{n}"
        out.append([label, [x * scale for x in g["xyz"]]])
        basis[label] = orbitals.ghost_basis_list(g["basis"])
    print(f"added {len(cfg.ghost_sites)} ghost site(s): "
          f"{[g['label'] for g in cfg.ghost_sites]}", file=sys.stderr)
    return out, basis


def _apply_ghosts(atoms, basis, spec):
    """Turn the atoms named by `spec` into ghost centres: basis functions, no nucleus.

    The counterpoise construction. Ghosting one fragment of a complex leaves the other
    fragment sitting in the FULL complex basis, so its energy carries the same basis-set
    superposition error the complex does; subtracting the two is then meaningful, where
    subtracting a bare-basis monomer is not.

    pyscf marks a centre as a ghost by its LABEL, so the basis dict needs a matching
    "GHOST-<E>" key for every element that gets ghosted. A dict basis is copied rather than
    mutated, since the caller's copy is shared with the manifest.

    Symmetry is deliberately left to the caller: ghosting half of a complex usually lowers
    the point group, and `symmetry auto` finds the right one from the surviving nuclei.
    """
    idx = set(orbital_select.parse_index_list(spec))
    if max(idx) > len(atoms):
        raise SystemExit(f"&geometry ghost names atom {max(idx)} but the geometry has "
                         f"{len(atoms)}")
    if len(idx) == len(atoms):
        raise SystemExit("&geometry ghost names every atom; nothing would be left")
    out = []
    ghosted = set()
    for i, (sym, xyz) in enumerate(atoms, start=1):
        if i in idx:
            out.append(["GHOST-" + sym.upper(), xyz])
            ghosted.add(sym.upper())
        else:
            out.append([sym, xyz])
    if isinstance(basis, dict):
        basis = dict(basis)
        for e in ghosted:
            for key in (e, e.capitalize(), e.upper(), e.lower()):
                if key in basis:
                    basis["GHOST-" + e] = basis[key]
                    break
            else:
                raise SystemExit(f"no basis entry for ghosted element {e!r}")
    print(f"ghosting {len(idx)} of {len(atoms)} atoms (counterpoise): "
          f"{sorted(ghosted)} become basis-only centres", file=sys.stderr)
    return out, basis


def run_scf(cfg, mol):
    """Tightly-converged RHF, with an optional reference-energy gate."""
    if cfg.lindep is not None:
        # canonical orthogonalization for diffuse/ghost sets: overlap eigenvalues below
        # the threshold are dropped (pyscf's built-in replacement for remove_linear_dep_)
        from pyscf.scf import hf as scf_hf
        scf_hf.remove_overlap_zero_eigenvalue = True
        scf_hf.overlap_zero_eigenvalue_threshold = cfg.lindep
    mf = scf.RHF(mol)
    if cfg.charges:
        # Point-charge embedding: qmmm adds the charges to get_hcore() and their interaction
        # with the nuclei to energy_nuc(), and every writer below takes both from mf, so the
        # FCIDUMP's one-electron integrals and core energy carry the field.
        from pyscf import qmmm
        import numpy as np
        q = np.array(cfg.charges)
        mf = qmmm.mm_charge(mf, q[:, 1:], q[:, 0], unit=cfg.charges_unit)
        print(f"embedding: {len(q)} point charges, total {q[:, 0].sum():+.6f} e",
              file=sys.stderr)
    mf.conv_tol = cfg.conv_tol
    mf.conv_tol_grad = cfg.conv_tol_grad
    mf.max_cycle = cfg.max_cycle
    # Convergence aids for non-covalent systems (see Config.init_guess). All default to
    # pyscf's own behaviour, so a deck that sets none of them runs exactly as before.
    if cfg.init_guess:
        mf.init_guess = cfg.init_guess
    if cfg.level_shift:
        mf.level_shift = cfg.level_shift
    if cfg.damp:
        mf.damp = cfg.damp
    mf.run()
    # Second-order fallback. DIIS on a stacked dimer can leave the gradient on a plateau well
    # above conv_tol_grad; newton() starts from those orbitals and converges quadratically.
    # Applied only after DIIS has actually failed, so a converged run is bit-for-bit unchanged.
    if cfg.soscf and not mf.converged:
        print(f"SCF: DIIS did not converge (E={mf.e_tot:.10f} Ha); retrying with soscf",
              file=sys.stderr)
        mf = mf.newton()
        mf.conv_tol = cfg.conv_tol
        mf.conv_tol_grad = cfg.conv_tol_grad
        mf.max_cycle = cfg.max_cycle
        mf.run()
    # An unconverged reference silently poisons every downstream ADC number, and the
    # energy can still look right to ~1e-6 Ha while the orbitals are not stationary.
    if not mf.converged:
        raise SystemExit(
            f"SCF did NOT converge in {cfg.max_cycle} cycles (E={mf.e_tot:.10f} Ha, "
            f"conv_tol={cfg.conv_tol:g}). Raise `max_cycle` in &scf.")
    if cfg.gate is not None and abs(mf.e_tot - cfg.gate) > 1e-4:
        raise SystemExit(
            f"SCF gate FAILED: E(SCF)={mf.e_tot:.10f} Ha, reference {cfg.gate:.10f} "
            f"Ha (|d|={abs(mf.e_tot - cfg.gate):.2e} > 1e-4). Check basis/geometry/"
            "cartesian setting.")
    if cfg.gate is not None:
        print(f"SCF gate OK: E(SCF)={mf.e_tot:.10f} Ha (ref {cfg.gate:.10f})")
    return mf


def _orbsym_labels(cfg, mol, mo_coeff):
    """1-based GAMESS-UK ORBSYM for mo_coeff columns; all-1 when symmetry is off."""
    if cfg.symmetry is False:
        return [1] * mo_coeff.shape[1]
    return gamess_orbsym(mol, mo_coeff)


def dump(cfg):
    """Build, solve, select the orbital space, and write FCIDUMP + sidecar + manifest."""
    mol = build_mol(cfg)
    mf = run_scf(cfg, mol)

    nmo = mf.mo_coeff.shape[1]
    sel = orbital_select.resolve(nmo, mol.nelectron, cfg.active, cfg.frozen_core,
                                 cfg.frozen_list)
    fcidump_path = cfg.resolve(cfg.fcidump)
    labels = None

    if cfg.orbitals in ("localized", "fragment"):
        # Rotated basis: localized occupied, per-atom compact virtuals, free complement
        # (orbitals.py beside this script). Not canonical: the FCIDUMP's Fock matrix is
        # not diagonal, which the sidecar and manifest record.
        import orbitals
        reals = orbitals.real_atoms(mol)
        names = fcidump_common.atom_names(mol)
        compact = cfg.compact_basis or (cfg.basis_name or "").lower()
        if not compact:
            raise SystemExit(f"&orbitals {cfg.orbitals} with a basis file needs compact_basis")
        if cfg.orbitals == "fragment":
            lb = orbitals.build_fragments(mol, mf, cfg.fragments, compact_basis=compact,
                                          thresh=cfg.compact_thresh)
        else:
            lb = orbitals.build(mol, mf, [names[a] for a in reals], compact_basis=compact,
                                thresh=cfg.compact_thresh, one_per_atom=cfg.one_per_atom)
        h1e, eri, ecore = orbitals.mo_integrals(mol, mf, lb.C)
        orbsym = lb.orbsym_gamess()
        fcidump.from_integrals(fcidump_path, h1e, eri, lb.nmo, mol.nelectron,
                               nuc=ecore, ms=cfg.spin, orbsym=orbsym, tol=_TOL,
                               float_format=_FLOAT_FMT)
        mo_side = lb.C
        norb, nelec, ncore = lb.nmo, mol.nelectron, 0
        ghost_names = list(names)
        gi = 0
        for a in range(mol.natm):
            if mol.atom_charge(a) == 0 and mol.atom_symbol(a).startswith("X") \
                    and gi < len(cfg.ghost_sites):
                ghost_names[a] = cfg.ghost_sites[gi]["label"]
                gi += 1
        labels = orbitals.sidecar_labels(mol, lb, extra={
            "atom_names": ghost_names,
            "lindep_threshold": cfg.lindep,
            "ghost_sites": cfg.ghost_sites,
            "kbj": [__import__("kbj").describe(b) for g in cfg.ghost_sites
                    for b in g["basis"] if __import__("kbj").is_spec(b)],
        })
        print(f"{cfg.orbitals} basis: {lb.nocc} occ, {lb.ncompact} compact, {lb.nfree} free; "
              f"IAO pop min {lb.metrics['occ_iao_pop_min']:.6f}, off-atom ghost weight "
              f"{lb.metrics['occ_ghost_pop_max']:.2e}, dropped {lb.metrics['n_dropped_lindep']}")
    elif sel.full:
        # Whole MO space: from_scf, then relabel ORBSYM (as gen_fcidump.py does).
        fcidump.from_scf(mf, fcidump_path, tol=_TOL, float_format=_FLOAT_FMT,
                         molpro_orbsym=True)
        orbsym = _orbsym_labels(cfg, mol, mf.mo_coeff)
        rewrite_fcidump_orbsym(fcidump_path, orbsym)
        mo_side = mf.mo_coeff
        norb, nelec, ncore = nmo, mol.nelectron, 0
    else:
        # Frozen-core + active/virtual selection via CASCI on reordered columns
        # (as gen_ref_fcidump.py does for the contiguous case).
        mo_reordered = mf.mo_coeff[:, sel.core0 + sel.active0]
        mc = mcscf.CASCI(mf, sel.ncas, sel.nelecas)
        mc.ncore = sel.ncore
        h1e, ecore = mc.get_h1eff(mo_coeff=mo_reordered)
        mo_act = mo_reordered[:, sel.ncore:]
        h2e = mc.get_h2eff(mo_act)
        orbsym = _orbsym_labels(cfg, mol, mo_act)
        fcidump.from_integrals(fcidump_path, h1e, h2e, sel.ncas, sel.nelecas,
                               nuc=ecore, ms=cfg.spin, orbsym=orbsym, tol=_TOL,
                               float_format=_FLOAT_FMT)
        mo_side = mo_act
        norb, nelec, ncore = sel.ncas, sel.nelecas, sel.ncore
    print(f"wrote {fcidump_path}  NORB={norb} NELEC={nelec} "
          f"nocc={nelec // 2} ncore_frozen={ncore}")

    args_molden = cfg.resolve(cfg.molden) if getattr(cfg, "molden", None) else None
    if cfg.sidecar:
        side = cfg.resolve(cfg.sidecar)
        extra = None
        if getattr(cfg, "cap", False):
            import cap
            extra = cap.cap_keys(mol, pad=cap.DEFAULT_PAD if cfg.cap_pad is None else cfg.cap_pad,
                                 box=cfg.cap_box)
            print(f"box CAP: half-lengths {extra['cap_box']} bohr about {extra['cap_centre']} "
                  f"(overlap check {extra['cap_overlap_check']:.1e})")
        doc = fcidump_common.write_sidecar(side, mol, mo_side, mf.get_ovlp(),
                                           dm=mf.make_rdm1(), labels=labels, extra=extra)
        print(f"wrote {side}  nAO={doc['nao']} atoms={doc['atom_names']} "
              f"dipole_origin={doc['dip_origin']}")

        # The sidecar is for ADCgo; a Molden file beside it is for the human, and is the
        # only artifact here that a GUI can render -- the sidecar has the coefficients but
        # no basis set, and no viewer can draw an orbital without the GTOs.
        if args_molden:
            fcidump_common.write_molden(args_molden, mol, mo_side,
                                        nelec_active=int(nelec), labels=labels)
            print(f"wrote {args_molden}  {mo_side.shape[1]} MOs, "
                  f"{int(nelec) // 2} occupied (orbital numbering matches ADCgo's)")

    if cfg.manifest:
        man = cfg.resolve(cfg.manifest)
        manifest = {
            "molecule": os.path.splitext(os.path.basename(cfg.geom_file))[0],
            "basis": cfg.basis_name or os.path.basename(cfg.basis_file),
            "cartesian": bool(cfg.cartesian),
            "norb": int(norb), "nelec": int(nelec), "ncore_frozen": int(ncore),
            "e_scf": float(mf.e_tot),
            "orbsym_gamess": [int(x) for x in orbsym],
            "canonical": cfg.orbitals == "canonical",
        }
        if cfg.gate is not None:
            manifest["e_scf_gate"] = cfg.gate
        if sel.full:
            manifest["e_mp2_corr"] = float(mp.MP2(mf).run().e_corr)
        if cfg.charges:
            manifest["point_charges"] = len(cfg.charges)
            manifest["point_charge_total"] = float(sum(c[0] for c in cfg.charges))
            # the nuclei-charges interaction, included in the FCIDUMP's core energy (and so
            # in e_scf); the charges' mutual interaction is a constant and is not
            manifest["e_nuc_charges"] = float(mf.energy_nuc() - mol.energy_nuc())
        fcidump_common.write_manifest(man, manifest)
        print(f"wrote {man}")

    print(f"E(SCF) = {mf.e_tot:.10f} Ha  NORB={norb} NELEC={nelec}  "
          f"ORBSYM={orbsym}")
    return mf


def config_from_args(args):
    """Build a Config from CLI flags (the non---input path)."""
    if not args.zmat:
        raise SystemExit("need --zmat (geometry) unless --input is given")
    if bool(args.basis_file) == bool(args.basis):
        raise SystemExit("give exactly one of --basis-file or --basis")
    if not args.fcidump:
        raise SystemExit("need --fcidump (output path)")
    sym = {"auto": True, "off": False}.get(
        (args.sym_group or "auto").lower(), args.sym_group)
    cfg = Config(
        base_dir=".",
        geom_file=args.zmat, unit=args.unit,
        basis_file=args.basis_file, basis_name=args.basis,
        cartesian=args.cartesian,
        charge=args.charge, spin=args.spin, symmetry=sym, gate=args.gate,
        max_cycle=args.max_cycle,
        frozen_core=args.frozen_core, frozen_list=args.frozen_list,
        active=args.active,
        fcidump=args.fcidump, sidecar=args.sidecar, manifest=args.manifest,
    )
    if args.point_charges:
        from adcgo_input import read_charges
        if isinstance(cfg.symmetry, str):
            raise SystemExit("--point-charges breaks the point group; drop --sym-group")
        cfg.charges, cfg.symmetry = read_charges(args.point_charges), False
    return cfg


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--molden", help="also write the MOs as a Molden file for GaussView/Molden/Avogadro/Jmol/Multiwfn; orbital numbering matches ADCgo's, so <55| in a state listing is MO 55 here")
    p.add_argument("--input", help="sectioned input file (see adcgo_input.py)")
    p.add_argument("--zmat", "--geometry", dest="zmat",
                   help="geometry file: GAMESS-UK zmat, .xyz, or Cartesian list")
    p.add_argument("--unit", help="override distance unit (angstrom|bohr)")
    p.add_argument("--basis-file", help="GAMESS-UK basis file")
    p.add_argument("--basis", help="named pyscf basis, e.g. cc-pvdz")
    p.add_argument("--cartesian", action="store_true",
                   help="use cartesian GTOs (needed for GAMESS-UK bases)")
    p.add_argument("--charge", type=int, default=0)
    p.add_argument("--point-charges", dest="point_charges",
                   help="file of 'q x y z' point charges (angstrom) to embed in")
    p.add_argument("--spin", type=int, default=0, help="2S (unpaired electrons)")
    p.add_argument("--sym-group", help="point group: auto|off|C2v|Cs|...")
    p.add_argument("--gate", type=float, help="reference E(SCF) gate (Ha)")
    p.add_argument("--max-cycle", type=int, dest="max_cycle", default=50,
                   help="SCF max iterations (default: pyscf's 50)")
    p.add_argument("--frozen-core", type=int, dest="frozen_core",
                   help="freeze N lowest MOs")
    p.add_argument("--frozen-list", dest="frozen_list",
                   help='freeze an explicit 1-based MO set, e.g. "2 to 6" (need not '
                        'be the lowest; for CVS on a non-lowest core)')
    p.add_argument("--active", help='GAMESS active list, e.g. "2 to 30"')
    p.add_argument("--fcidump", help="output FCIDUMP path")
    p.add_argument("--sidecar", help="output C/S sidecar JSON path")
    p.add_argument("--manifest", help="output manifest JSON path")
    args = p.parse_args(argv)

    cfg = parse_input_file(args.input) if args.input else config_from_args(args)
    if getattr(args, "molden", None):
        cfg.molden = args.molden
    dump(cfg)


if __name__ == "__main__":
    main()
