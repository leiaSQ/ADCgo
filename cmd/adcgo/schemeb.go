package main

import (
	"fmt"
	"math"
	"os"
	"slices"

	"gonum.org/v1/gonum/mat"

	"github.com/leiaSQ/ADCgo/internal/adc/fano"
	"github.com/leiaSQ/ADCgo/internal/adc/mo"
	"github.com/leiaSQ/ADCgo/internal/adc/parallel"
	"github.com/leiaSQ/ADCgo/internal/adc/sip"
	"github.com/leiaSQ/goHPC/backend"
)

// schemeb.go — the driver side of Fano scheme B (-fano-scheme b): adapted intermediate
// states (fano/adapted.go) built from the SIP secular matrix, classified by the two-hole
// character of each adapted state over SITE-localized occupied orbitals.
//
// For every particle orbital p, the 2h1p configurations with particle p span a block of
// the secular matrix whose eigenvectors are the adapted states: correlated dication
// states with an extra electron in p. Each adapted state is classified on its own:
//
//   - inner: its two-hole weight on pairs containing an inner-valence hole
//     (-fano-b-inner) — part of the decaying state's dressing, Q;
//   - one-site: its weight with both holes on one site, measured after rotating the
//     occupied orbitals onto the sites — shake-up satellites and closed double
//     ionization, excluded from both by default (-fano-b-onesite x), or bound (q);
//   - otherwise two-site: an open ICD/ETMD channel, P.
//
// The site character is computed from the spin-orbital two-hole amplitude, rotated, so it
// needs no spin-coupling convention: sip.DetExpansion gives each configuration over
// determinants, and the norm of the rotated antisymmetric amplitude restricted to same-
// site pairs is the one-site weight. 1h rows are Q; 3h2p rows keep the class the scheme A
// rule (-fano-qp / -fano-q) gives them — for a valence vacancy every triply ionized
// channel is closed, so they are not rotated.

// schemeBStats is what the run records about the adapted basis.
type schemeBStats struct {
	Blocks   int `json:"blocks"`
	AdaptedQ int `json:"adapted_q"`
	AdaptedP int `json:"adapted_p"`
	AdaptedX int `json:"adapted_x"`
	// AdaptedXBound counts two-site adapted states excluded for a compact (bound) particle,
	// and CompactVirtuals the virtuals classified compact (-fano-b-particle free).
	AdaptedXBound   int      `json:"adapted_x_bound_particle"`
	CompactVirtuals int      `json:"compact_virtuals"`
	LocalizeMin     float64  `json:"site_localization_min"` // smallest kept site-projection eigenvalue
	Sites           []string `json:"sites"`
	InnerOrbs       []int    `json:"inner_orbitals"`
	// Channels is -fano-scheme c's cut per two-hole irrep.
	Channels []channelCut `json:"channels,omitempty"`
}

// channelCut is where -fano-scheme c cut one two-hole irrep's first-order channels: the
// open count and the eigenvalues either side of the cut (eV, 0 where there is none).
type channelCut struct {
	Irrep       int     `json:"irrep_2h"` // 1-based, FCIDUMP order
	Channels    int     `json:"channels"`
	Open        int     `json:"open"`
	LastOpenEV  float64 `json:"last_open_ev,omitempty"`
	FirstShutEV float64 `json:"first_closed_ev,omitempty"`
}

// siteLocalize returns L (nocc x nocc, orthogonal): column k' is a site-localized
// occupied orbital over the canonical occupied ones, and owner[k'] its site. For each
// site the occupied space's projection onto the site's AO span, W_F = (S C_o)_F^T S_FF^-1
// (S C_o)_F, has eigenvalues near 1 for the directions the site owns.
//
// The site spans are not orthogonal to each other, so a direction can project strongly
// onto two of them — measured on the water dimer with a KBJ continuum set on each oxygen:
// the donor's span took 5 directions above 1/2 for its 4 orbitals. Directions are
// therefore assigned competitively: every site's eigenpairs in descending eigenvalue,
// each accepted only if more than half of it is new (orthogonal to those already
// accepted), until nocc are placed. Ghost-centre AOs are left out of the site spans when
// the sidecar marks them (atom_charges): occupied orbitals have no business there, and a
// diffuse set only blurs the boundary. The accepted directions are Loewdin-
// orthonormalized; the smallest accepted eigenvalue is the localization quality.
func siteLocalize(md *mo.Data, nocc int, siteOf []int, nsites int) (*mat.Dense, []int, float64, error) {
	nao := md.NAO
	SC := mat.NewDense(nao, nocc, nil)
	for mu := range nao {
		for k := range nocc {
			var s float64
			for nu := range nao {
				s += md.S.At(mu, nu) * md.C.At(nu, k)
			}
			SC.Set(mu, k, s)
		}
	}
	type candidate struct {
		site int
		w    float64
		vec  []float64
	}
	var cands []candidate
	var cols [][]float64
	var owner []int
	minKept := math.Inf(1)
	counts := make([]int, nsites)
	for f := range nsites {
		var aos []int
		for mu := range nao {
			a := md.AOAtom[mu]
			if a < 0 || a >= len(siteOf) || siteOf[a] != f {
				continue
			}
			if md.HasDipole && len(md.AtomCharges) == len(md.AtomNames) && md.AtomCharges[a] == 0 {
				continue // ghost centre
			}
			aos = append(aos, mu)
		}
		if len(aos) == 0 {
			continue
		}
		m := len(aos)
		Sff := mat.NewSymDense(m, nil)
		for i, mu := range aos {
			for j, nu := range aos {
				Sff.SetSym(i, j, md.S.At(mu, nu))
			}
		}
		var ev mat.EigenSym
		if !ev.Factorize(Sff, true) {
			return nil, nil, 0, fmt.Errorf("site %d: overlap eigendecomposition failed", f)
		}
		w := ev.Values(nil)
		var V mat.Dense
		ev.VectorsTo(&V)
		Sinv := mat.NewDense(m, m, nil) // pseudo-inverse: diffuse sets can be near-dependent
		cut := 1e-10 * slices.Max(w)
		for k, wk := range w {
			if wk <= cut {
				continue
			}
			for i := range m {
				for j := range m {
					Sinv.Set(i, j, Sinv.At(i, j)+V.At(i, k)*V.At(j, k)/wk)
				}
			}
		}
		B := mat.NewDense(m, nocc, nil)
		for i, mu := range aos {
			for k := range nocc {
				B.Set(i, k, SC.At(mu, k))
			}
		}
		var t1, W mat.Dense
		t1.Mul(Sinv, B)
		W.Mul(B.T(), &t1)
		Ws := mat.NewSymDense(nocc, nil)
		for i := range nocc {
			for j := range nocc {
				Ws.SetSym(i, j, 0.5*(W.At(i, j)+W.At(j, i)))
			}
		}
		var ew mat.EigenSym
		if !ew.Factorize(Ws, true) {
			return nil, nil, 0, fmt.Errorf("site %d: projection eigendecomposition failed", f)
		}
		wv := ew.Values(nil)
		var U mat.Dense
		ew.VectorsTo(&U)
		for k, wk := range wv {
			if wk > 0.1 {
				col := make([]float64, nocc)
				for i := range nocc {
					col[i] = U.At(i, k)
				}
				cands = append(cands, candidate{f, wk, col})
			}
		}
	}
	slices.SortStableFunc(cands, func(a, b candidate) int {
		switch {
		case a.w > b.w:
			return -1
		case a.w < b.w:
			return 1
		}
		return 0
	})
	var basis [][]float64 // orthonormal span of the accepted directions
	for _, c := range cands {
		if len(cols) == nocc {
			break
		}
		r := slices.Clone(c.vec)
		for _, b := range basis {
			var d float64
			for i := range nocc {
				d += b[i] * r[i]
			}
			for i := range nocc {
				r[i] -= d * b[i]
			}
		}
		var nr float64
		for _, x := range r {
			nr += x * x
		}
		if nr <= 0.5 {
			continue // mostly a direction another site already owns
		}
		for i := range r {
			r[i] /= math.Sqrt(nr)
		}
		basis = append(basis, r)
		cols = append(cols, c.vec)
		owner = append(owner, c.site)
		counts[c.site]++
		minKept = math.Min(minKept, c.w)
	}
	if len(cols) != nocc {
		return nil, nil, 0, fmt.Errorf("site localization found %d site-owned occupied directions "+
			"(per site %v), the space has %d occupied orbitals; the -group sites must cover the "+
			"molecules the occupied orbitals live on", len(cols), counts, nocc)
	}
	X := mat.NewDense(nocc, nocc, nil)
	for k, c := range cols {
		X.SetCol(k, c)
	}
	// Loewdin: L = X (X^T X)^-1/2
	var G mat.Dense
	G.Mul(X.T(), X)
	Gs := mat.NewSymDense(nocc, nil)
	for i := range nocc {
		for j := range nocc {
			Gs.SetSym(i, j, 0.5*(G.At(i, j)+G.At(j, i)))
		}
	}
	var eg mat.EigenSym
	if !eg.Factorize(Gs, true) {
		return nil, nil, 0, fmt.Errorf("site localization: Loewdin eigendecomposition failed")
	}
	gv := eg.Values(nil)
	if slices.Min(gv) < 1e-8 {
		return nil, nil, 0, fmt.Errorf("site localization: the site-owned directions are linearly "+
			"dependent (smallest Gram eigenvalue %.3g); the sites overlap", slices.Min(gv))
	}
	var Ug mat.Dense
	eg.VectorsTo(&Ug)
	isq := mat.NewDense(nocc, nocc, nil)
	for i := range nocc {
		for j := range nocc {
			var s float64
			for k := range nocc {
				s += Ug.At(i, k) * Ug.At(j, k) / math.Sqrt(gv[k])
			}
			isq.Set(i, j, s)
		}
	}
	var L mat.Dense
	L.Mul(X, isq)
	return &L, owner, minKept, nil
}

// twoHoleCharacter returns, for an adapted state with amplitudes u over the 2h1p rows of
// one particle block, its inner-valence weight and its one-site weight. dets[i] is
// rows[i]'s determinant expansion; L and owner are the site localization; inner flags the
// inner-valence spatial orbitals.
func twoHoleCharacter(u []float64, dets [][]sip.DetTerm, nocc int, L *mat.Dense, owner []int,
	inner []bool) (innerW, oneSite float64) {
	nso := 2 * nocc
	amps := map[int]*mat.Dense{} // per particle spin orbital: antisymmetric hole amplitude
	for i, terms := range dets {
		for _, t := range terms {
			if len(t.Holes) != 2 || len(t.Parts) != 1 {
				continue
			}
			A := t.Parts[0]
			T, ok := amps[A]
			if !ok {
				T = mat.NewDense(nso, nso, nil)
				amps[A] = T
			}
			k, l := t.Holes[0], t.Holes[1]
			v := u[i] * t.Coef
			T.Set(k, l, T.At(k, l)+v)
			T.Set(l, k, T.At(l, k)-v)
		}
	}
	// Spin-orbital rotation: holes keep their spin; spatial part by L.
	Ls := mat.NewDense(nso, nso, nil)
	for k := range nocc {
		for kp := range nocc {
			Ls.Set(2*k, 2*kp, L.At(k, kp))
			Ls.Set(2*k+1, 2*kp+1, L.At(k, kp))
		}
	}
	var norm float64
	for _, T := range amps {
		for K := range nso {
			for Lh := K + 1; Lh < nso; Lh++ {
				v := T.At(K, Lh)
				norm += v * v
				if inner[K/2] || inner[Lh/2] {
					innerW += v * v
				}
			}
		}
		var t1, Tr mat.Dense
		t1.Mul(T, Ls)
		Tr.Mul(Ls.T(), &t1)
		for K := range nso {
			for Lh := K + 1; Lh < nso; Lh++ {
				if owner[K/2] == owner[Lh/2] {
					v := Tr.At(K, Lh)
					oneSite += v * v
				}
			}
		}
	}
	if norm == 0 {
		return 0, 0
	}
	return innerW / norm, oneSite / norm
}

// splitVirtuals rotates the canonical virtuals vs (relative indices of one irrep) into
// compact and free ones: compact are the directions of the real-atom AO span projected
// onto these virtuals with eigenvalue above thresh, free their orthogonal complement (all
// diffuse and ghost-centre content), each Fock-canonicalized. It returns V (column j is
// rotated virtual j over the canonical ones, compact first) and the kind per column.
// Ghost centres are the atoms of zero nuclear charge, so the sidecar must carry them.
func splitVirtuals(md *mo.Data, eps []float64, nocc int, vs []int, thresh float64) (*mat.Dense, []bool, error) {
	if !md.HasDipole || len(md.AtomCharges) != len(md.AtomNames) {
		return nil, nil, fmt.Errorf("-fano-b-particle free needs the sidecar's atom_charges to tell " +
			"real atoms from ghost centres")
	}
	var real []int
	for mu := range md.NAO {
		if a := md.AOAtom[mu]; a >= 0 && md.AtomCharges[a] > 0 {
			real = append(real, mu)
		}
	}
	nv, nr := len(vs), len(real)
	// Bm = C_v^T S chi_real (nv x nreal): the real-atom AOs over these virtuals.
	Bm := mat.NewDense(nv, nr, nil)
	for i, a := range vs {
		col := nocc + a
		for x, mu := range real {
			var sum float64
			for nu := range md.NAO {
				sum += md.C.At(nu, col) * md.S.At(nu, mu)
			}
			Bm.Set(i, x, sum)
		}
	}
	var G mat.Dense
	G.Mul(Bm.T(), Bm)
	Gs := mat.NewSymDense(nr, nil)
	for i := range nr {
		for j := range nr {
			Gs.SetSym(i, j, 0.5*(G.At(i, j)+G.At(j, i)))
		}
	}
	var eg mat.EigenSym
	if !eg.Factorize(Gs, true) {
		return nil, nil, fmt.Errorf("compact virtual split: eigendecomposition failed")
	}
	w := eg.Values(nil)
	var Ug mat.Dense
	eg.VectorsTo(&Ug)
	var comp [][]float64
	for k, wk := range w {
		if wk <= thresh {
			continue
		}
		c := make([]float64, nv)
		for i := range nv {
			var sum float64
			for x := range nr {
				sum += Bm.At(i, x) * Ug.At(x, k)
			}
			c[i] = sum / math.Sqrt(wk)
		}
		comp = append(comp, c)
	}
	nc := len(comp)
	// Free = the complement: eigenvectors of I - Cc Cc^T with eigenvalue ~1.
	P := mat.NewSymDense(nv, nil)
	for i := range nv {
		for j := range nv {
			var sum float64
			for k := range nc {
				sum += comp[k][i] * comp[k][j]
			}
			v := -sum
			if i == j {
				v++
			}
			P.SetSym(i, j, v)
		}
	}
	var ep mat.EigenSym
	if !ep.Factorize(P, true) {
		return nil, nil, fmt.Errorf("free virtual complement: eigendecomposition failed")
	}
	pw := ep.Values(nil)
	var Up mat.Dense
	ep.VectorsTo(&Up)
	var free [][]float64
	for k, v := range pw {
		if v > 0.5 {
			c := make([]float64, nv)
			for i := range nv {
				c[i] = Up.At(i, k)
			}
			free = append(free, c)
		}
	}
	if nc+len(free) != nv {
		return nil, nil, fmt.Errorf("compact/free split of %d virtuals gave %d + %d", nv, nc, len(free))
	}
	// Fock-canonicalize each set (the Fock matrix is diag(eps) over canonical virtuals).
	canon := func(set [][]float64) [][]float64 {
		m := len(set)
		if m == 0 {
			return nil
		}
		F := mat.NewSymDense(m, nil)
		for x := range m {
			for y := range m {
				var sum float64
				for i, a := range vs {
					sum += set[x][i] * eps[nocc+a] * set[y][i]
				}
				F.SetSym(x, y, sum)
			}
		}
		var ef mat.EigenSym
		ef.Factorize(F, true)
		var Uf mat.Dense
		ef.VectorsTo(&Uf)
		out := make([][]float64, m)
		for k := range m {
			c := make([]float64, nv)
			for x := range m {
				for i := range nv {
					c[i] += set[x][i] * Uf.At(x, k)
				}
			}
			out[k] = c
		}
		return out
	}
	all := append(canon(comp), canon(free)...)
	V := mat.NewDense(nv, nv, nil)
	kind := make([]bool, nv)
	for j, c := range all {
		V.SetCol(j, c)
		kind[j] = j < nc
	}
	return V, kind, nil
}

// schemeBSpace is a scheme B subspace: rows of the adapted parent, each keeping its
// parent row's holes (its class), which is all fano.SelectDiscrete, ClassWeights and the
// census read from it.
type schemeBSpace struct {
	parent fano.Space
	rows   []int
	main   int
}

func (s *schemeBSpace) Size() int          { return len(s.rows) }
func (s *schemeBSpace) MainBlockSize() int { return s.main }
func (s *schemeBSpace) Holes(r int, dst []int) []int {
	return s.parent.Holes(s.rows[r], dst)
}

// adaptedFamily is the fanoFamily of scheme B: restrictions of T^T M T.
type adaptedFamily struct {
	parent fano.Space
	full   *fano.AdaptedOperator
	sf     sipFamily // builds the parent's sub-block on a small support
}

// ownedSub is a restriction over an operator it built, which it releases.
type ownedSub struct {
	*fano.SubOperator
	mx fanoMatrix
}

func (o ownedSub) Release() { o.mx.Release() }

func (f adaptedFamily) restrict(rows []int) (fano.Space, error) {
	main := 0
	for _, r := range rows {
		if r < f.parent.MainBlockSize() {
			main++
		}
	}
	return &schemeBSpace{parent: f.parent, rows: rows, main: main}, nil
}

// matrix restricts T^T M T to sp. When T maps sp's rows into a small part of the parent
// (P: the 2h1p class), M is assembled on that support alone, so a product costs a 2h1p
// block instead of a full parent mat-vec, which for ADC(2,2) is the whole 3h2p apply.
func (f adaptedFamily) matrix(ch *chooser, label string, sp fano.Space) (fanoMatrix, error) {
	if sp == f.parent {
		return f.full, nil
	}
	s, ok := sp.(*schemeBSpace)
	if !ok {
		return nil, fmt.Errorf("fano: scheme B family given a %T", sp)
	}
	ad := f.full.Transform()
	u := ad.Support(s.rows)
	if f.sf.parent == nil || 2*len(u) > ad.Size() {
		return fano.NewSubOperator(f.full, f.full.Backend(), s.rows, s.main, f.full.DiagonalHost()), nil
	}
	fmt.Fprintf(os.Stderr, "adcgo: fano: %s: the adapted rows span %d of %d parent rows; "+
		"assembling that sub-block\n", label, len(u), ad.Size())
	adU, err := ad.Restrict(u)
	if err != nil {
		return nil, err
	}
	sub, err := f.sf.restrict(u)
	if err != nil {
		return nil, err
	}
	mx, err := f.sf.matrix(ch, label, sub)
	if err != nil {
		return nil, err
	}
	be := mx.Backend()
	dv := mx.Diagonal(be)
	d := be.Download(dv)
	be.Free(dv)
	op, err := fano.NewAdaptedOperator(mx, be, adU, d)
	if err != nil {
		mx.Release()
		return nil, err
	}
	pos := make(map[int]int, len(u))
	for i, r := range u {
		pos[r] = i
	}
	rows := make([]int, len(s.rows))
	for i, r := range s.rows {
		rows[i] = pos[r]
	}
	return ownedSub{fano.NewSubOperator(op, be, rows, s.main, op.DiagonalHost()), mx}, nil
}

// buildSchemeB constructs the adapted basis, classifies it and returns the scheme B
// partition and family. base is the scheme A partition of the hole rule, which decides
// the 3h2p rows. pmx is the parent ADC matrix (the caller releases it).
func buildSchemeB(cfg fanoConfig, ssp *sip.Space, f sipFamily, pmx fanoMatrix, base *fano.Partition,
	eps []float64, nocc int, orbSym []int) (*fano.Partition, adaptedFamily, schemeBStats, error) {

	var st schemeBStats
	if cfg.sip.moPath == "" {
		return nil, adaptedFamily{}, st, fmt.Errorf("-fano-scheme b needs -mo: the adapted states are " +
			"classified by where their two holes sit")
	}
	md, err := mo.ReadCanonical(cfg.sip.moPath)
	if err != nil {
		return nil, adaptedFamily{}, st, err
	}
	return buildSchemeBWith(md, cfg, ssp, f, pmx, base, eps, nocc, orbSym)
}

// holeGroup is the 2h1p rows sharing (k, l, spin function): one row per particle of the
// group's particle irrep g, in that irrep's virtual order.
type holeGroup struct {
	rows []int
	g    int
}

// sipHoleGroups collects the 2h1p hole groups of ssp and checks that each holds every
// virtual of its particle irrep (vlist: irrep -> relative virtual indices), which is what
// lets row j of every group of one irrep be the same particle.
func sipHoleGroups(ssp *sip.Space, nocc int, irrepOf func(int) int, vlist map[int][]int) ([]holeGroup, error) {
	var groups []holeGroup
	key := map[[3]int]int{}
	for row := ssp.BeginSat; row < len(ssp.Configs); row++ {
		c := ssp.Configs[row]
		k := [3]int{c.Occ[0], c.Occ[1], c.Typ}
		gi, ok := key[k]
		if !ok {
			gi = len(groups)
			key[k] = gi
			groups = append(groups, holeGroup{g: irrepOf(nocc + c.Vir)})
		}
		groups[gi].rows = append(groups[gi].rows, row)
	}
	for _, hg := range groups {
		if len(hg.rows) != len(vlist[hg.g]) {
			return nil, fmt.Errorf("fano: a 2h1p hole group has %d particles, its irrep has %d virtuals",
				len(hg.rows), len(vlist[hg.g]))
		}
	}
	return groups, nil
}

// buildSchemeBWith is buildSchemeB over an already loaded sidecar.
func buildSchemeBWith(md *mo.Data, cfg fanoConfig, ssp *sip.Space, f sipFamily, pmx fanoMatrix,
	base *fano.Partition, eps []float64, nocc int, orbSym []int) (*fano.Partition, adaptedFamily, schemeBStats, error) {

	var st schemeBStats
	names, siteOf, err := columnSites(md, cfg.sites)
	if err != nil {
		return nil, adaptedFamily{}, st, err
	}
	L, owner, lmin, err := siteLocalize(md, nocc, siteOf, len(names))
	if err != nil {
		return nil, adaptedFamily{}, st, err
	}
	r, err := newOrbitalResolver(eps[:nocc], md, cfg.sites)
	if err != nil {
		return nil, adaptedFamily{}, st, err
	}
	innerList, err := r.list(cfg.bInner)
	if err != nil {
		return nil, adaptedFamily{}, st, fmt.Errorf("-fano-b-inner: %w", err)
	}
	inner := make([]bool, nocc)
	for _, o := range innerList {
		inner[o] = true
	}
	st.Sites, st.InnerOrbs, st.LocalizeMin = names, innerList, lmin
	fmt.Fprintf(os.Stderr, "adcgo: fano: scheme B: %d occupied orbitals localized onto sites %v "+
		"(smallest site projection %.4f); inner valence %v\n", nocc, names, lmin, innerList)

	n := ssp.Size()
	class := make([]fano.Class, n)
	for row := range n {
		switch {
		case row < ssp.MainBlockSize():
			class[row] = fano.ClassQ
		case base.QIndex(row) >= 0:
			class[row] = fano.ClassQ
		case base.PIndex(row) >= 0:
			class[row] = fano.ClassP
		default:
			class[row] = fano.ClassX
		}
	}

	// Virtual rotation per irrep: identity, or compact | free (-fano-b-particle free).
	norb := ssp.Norb
	irrepOf := func(orb int) int {
		if orbSym == nil {
			return 0
		}
		return orbSym[orb] - 1
	}
	vlist := map[int][]int{} // irrep -> relative virtual indices, ascending (sip's virBySym order)
	for a := range norb - nocc {
		g := irrepOf(nocc + a)
		vlist[g] = append(vlist[g], a)
	}
	irreps := make([]int, 0, len(vlist))
	for g := range vlist {
		irreps = append(irreps, g)
	}
	slices.Sort(irreps)
	V := map[int]*mat.Dense{}
	compact := map[int][]bool{}
	for _, g := range irreps {
		vs := vlist[g]
		if cfg.bParticle == "free" {
			Vg, cg, err := splitVirtuals(md, eps, nocc, vs, cfg.bCompactThresh)
			if err != nil {
				return nil, adaptedFamily{}, st, err
			}
			V[g], compact[g] = Vg, cg
			for _, c := range cg {
				if c {
					st.CompactVirtuals++
				}
			}
		} else {
			Vg := mat.NewDense(len(vs), len(vs), nil)
			for k := range vs {
				Vg.Set(k, k, 1)
			}
			V[g], compact[g] = Vg, make([]bool, len(vs))
		}
	}
	if cfg.bParticle == "free" {
		fmt.Fprintf(os.Stderr, "adcgo: fano: scheme B: %d of %d virtuals compact (real-atom AO span), "+
			"the rest free; a two-site adapted state is P only with a free particle\n",
			st.CompactVirtuals, norb-nocc)
	}

	groups, err := sipHoleGroups(ssp, nocc, irrepOf, vlist)
	if err != nil {
		return nil, adaptedFamily{}, st, err
	}

	// The dense 2h1p/2h1p block of the parent, exactly (a restriction, scheme A's argument).
	sat := make([]int, 0, len(ssp.Configs)-ssp.BeginSat)
	for row := ssp.BeginSat; row < len(ssp.Configs); row++ {
		sat = append(sat, row)
	}
	bm := sip.New(ssp.Restrict(sat), f.ints, eps, f.cfg.order, backend.Gonum{})
	bm.SetVariant(f.v)
	if f.cfg.sig != nil {
		bm.SetStaticSelfEnergy(f.cfg.sig)
	}
	M2 := bm.BuildMatrix()
	bm.Release()
	off := ssp.BeginSat

	// Particle blocks: for rotated particle j of irrep g, A_j[G][G'] = (V^T B_GG' V)[j][j]
	// with B_GG' the 2h1p block between hole groups G and G'. With the identity rotation
	// this is exactly the sub-block of M over the rows with particle j.
	var outerBlocks, blocks []fano.AdaptedBlock
	for _, g := range irreps {
		vs := vlist[g]
		var gs []int
		for gi, hg := range groups {
			if hg.g == g {
				gs = append(gs, gi)
			}
		}
		if len(gs) == 0 {
			continue
		}
		nv, ng := len(vs), len(gs)
		Vg := V[g]
		A := make([]*mat.SymDense, nv)
		for j := range nv {
			A[j] = mat.NewSymDense(ng, nil)
		}
		B := mat.NewDense(nv, nv, nil)
		var t1, VtBV mat.Dense
		for x, g1 := range gs {
			for y := x; y < ng; y++ {
				g2 := gs[y]
				for i, r1 := range groups[g1].rows {
					for k, r2 := range groups[g2].rows {
						B.Set(i, k, M2.At(r1-off, r2-off))
					}
				}
				t1.Mul(B, Vg)
				VtBV.Mul(Vg.T(), &t1)
				for j := range nv {
					A[j].SetSym(x, y, VtBV.At(j, j))
				}
			}
		}
		if cfg.bParticle == "free" {
			Ug := backend.NewMat(nv, nv)
			for a := range nv {
				for b := range nv {
					Ug.Set(a, b, Vg.At(a, b))
				}
			}
			for _, gi := range gs {
				outerBlocks = append(outerBlocks, fano.AdaptedBlock{Rows: groups[gi].rows, U: Ug,
					Values: make([]float64, nv)})
			}
		}
		for j := range nv {
			rows := make([]int, ng)
			Am := backend.NewMat(ng, ng)
			for x, gi := range gs {
				rows[x] = groups[gi].rows[j]
				for y := range ng {
					Am.Set(x, y, A[j].At(x, y))
				}
			}
			vals, U := backend.Gonum{}.SymEig(Am)
			blocks = append(blocks, fano.AdaptedBlock{Rows: rows, U: U, Values: vals})

			dets := make([][]sip.DetTerm, ng)
			for x, row := range rows {
				if dets[x], err = ssp.DetExpansion(row); err != nil {
					return nil, adaptedFamily{}, st, err
				}
			}
			u := make([]float64, ng)
			for q := range ng {
				for x := range ng {
					u[x] = U.At(x, q)
				}
				iw, one := twoHoleCharacter(u, dets, nocc, L, owner, inner)
				pos := rows[q]
				switch {
				case iw >= cfg.bCut:
					class[pos] = fano.ClassQ
					st.AdaptedQ++
				case one >= cfg.bCut:
					if cfg.bOneSite == "q" {
						class[pos] = fano.ClassQ
						st.AdaptedQ++
					} else {
						class[pos] = fano.ClassX
						st.AdaptedX++
					}
				case cfg.bParticle == "free" && compact[g][j]:
					class[pos] = fano.ClassX
					st.AdaptedXBound++
				default:
					class[pos] = fano.ClassP
					st.AdaptedP++
				}
			}
		}
	}
	slices.SortFunc(blocks, func(a, b fano.AdaptedBlock) int { return a.Rows[0] - b.Rows[0] })
	st.Blocks = len(blocks)
	ad, err := fano.NewAdapted(n, blocks)
	if err != nil {
		return nil, adaptedFamily{}, st, err
	}
	if len(outerBlocks) > 0 {
		outer, err := fano.NewAdapted(n, outerBlocks)
		if err != nil {
			return nil, adaptedFamily{}, st, err
		}
		if ad, err = fano.Compose(outer, ad); err != nil {
			return nil, adaptedFamily{}, st, err
		}
	}
	be := pmx.Backend()
	dv := pmx.Diagonal(be)
	pdiag := be.Download(dv)
	be.Free(dv)
	full, err := fano.NewAdaptedOperator(pmx, be, ad, pdiag)
	if err != nil {
		return nil, adaptedFamily{}, st, err
	}
	holes := func(row int) int { return len(ssp.Holes(row, nil)) }
	desc := fmt.Sprintf("scheme B: %d particle blocks (particle %s); adapted 2h1p states Q %d (inner >= %.2f), "+
		"P %d (two-site%s), %s %d (one-site >= %.2f), EXCLUDED %d (two-site, bound particle); 1h in Q; "+
		"3h2p by the hole rule [%s]",
		st.Blocks, cfg.bParticle, st.AdaptedQ, cfg.bCut, st.AdaptedP,
		map[string]string{"free": ", free particle", "any": ""}[cfg.bParticle],
		map[string]string{"x": "EXCLUDED", "q": "Q"}[cfg.bOneSite], st.AdaptedX, cfg.bCut, st.AdaptedXBound,
		base.Selector())
	part := fano.NewPartitionFromClasses(class, ssp.MainBlockSize(), holes, desc)
	return part, adaptedFamily{parent: ssp, full: full, sf: f}, st, nil
}

// defaultCBasis is -fano-c-basis when it is not given: Fano-ADC22's selection.
const defaultCBasis = "overlap"

// buildSchemeC is -fano-scheme c, Fano-ADC22's channel partition. A channel is an
// eigenvector of the first-order two-hole matrix over canonical occupied orbitals,
//
//	K_KL,MN = -(eps_K + eps_L) delta + <KL||MN>   (spin orbitals, K < L, M < N),
//
// singlet and triplet alike. P is the lowest -fano-c-open[i] channels of two-hole irrep i,
// each times every virtual; Q is every other 2h1p state, the 1h class and, as in scheme A,
// the 3h2p rows the hole rule binds. Nothing is excluded.
//
// The particle is a spectator in K, so one rotation serves every particle of an irrep: it
// is built once in the 2h1p rows of the first particle, from each row's two-hole
// amplitude (sip.DetExpansion), which keeps it in sip's own spin functions and phases.
// The Ne2 parity runs could use scheme B because every 2p^-2 channel was open there,
// and a rotation inside an entirely selected span changes nothing; a partial selection
// needs the channels themselves.
//
// -fano-c-basis block selects instead within each particle's own 2h1p block of the
// secular matrix (scheme B's adapted states, which depend on the particle): the lowest
// -fano-c-open of them per particle. -fano-c-basis overlap diagonalizes the same blocks
// but keeps, per particle, the -fano-c-open eigenvectors with the largest weight on the
// open first-order channels, whatever their energy order. The bases span different P
// spaces as soon as a channel is closed. overlap is the default: it is the selection
// Fano-ADC22 makes, and the one its widths were reproduced with.
func buildSchemeC(cfg fanoConfig, ssp *sip.Space, f sipFamily, pmx fanoMatrix, base *fano.Partition,
	eps []float64, nocc int, orbSym []int) (*fano.Partition, adaptedFamily, schemeBStats, error) {

	var st schemeBStats
	irrepOf := func(orb int) int {
		if orbSym == nil {
			return 0
		}
		return orbSym[orb] - 1
	}
	vlist := map[int][]int{}
	for a := range ssp.Norb - nocc {
		g := irrepOf(nocc + a)
		vlist[g] = append(vlist[g], a)
	}
	groups, err := sipHoleGroups(ssp, nocc, irrepOf, vlist)
	if err != nil {
		return nil, adaptedFamily{}, st, err
	}
	n := ssp.Size()
	class := make([]fano.Class, n)
	for row := range n {
		switch {
		case row < ssp.MainBlockSize(), base.QIndex(row) >= 0:
			class[row] = fano.ClassQ
		case base.PIndex(row) >= 0:
			class[row] = fano.ClassP
		default:
			class[row] = fano.ClassX
		}
	}

	cBasis := cfg.cBasis
	if cBasis == "" {
		cBasis = defaultCBasis
	}
	overlap := cBasis == "overlap"
	block := overlap || cBasis == "block"
	var K *mat.SymDense
	if !block || overlap {
		K = firstOrderTwoHole(f, eps, nocc)
	}
	nso := 2 * nocc
	pair := func(a, b int) int { return a*(2*nso-a-1)/2 + (b - a - 1) } // a < b

	// The dense 2h1p block of the parent, for the rotated diagonal (the preconditioner).
	sat := make([]int, 0, len(ssp.Configs)-ssp.BeginSat)
	for row := ssp.BeginSat; row < len(ssp.Configs); row++ {
		sat = append(sat, row)
	}
	bm := sip.New(ssp.Restrict(sat), f.ints, eps, f.cfg.order, backend.Gonum{})
	bm.SetVariant(f.v)
	if f.cfg.sig != nil {
		bm.SetStaticSelfEnergy(f.cfg.sig)
	}
	M2 := bm.BuildMatrix()
	bm.Release()
	off := ssp.BeginSat

	byIrrep := map[int][]int{} // particle irrep -> hole groups
	for gi, hg := range groups {
		byIrrep[hg.g] = append(byIrrep[hg.g], gi)
	}
	pIrreps := make([]int, 0, len(byIrrep))
	for g := range byIrrep {
		pIrreps = append(pIrreps, g)
	}
	slices.Sort(pIrreps)
	var blocks []fano.AdaptedBlock
	for _, g := range pIrreps {
		gs := byIrrep[g]
		ng := len(gs)
		c0 := ssp.Configs[groups[gs[0]].rows[0]]
		h2 := irrepOf(c0.Occ[0]) ^ irrepOf(c0.Occ[1])
		if h2 >= len(cfg.cOpen) {
			return nil, adaptedFamily{}, st, fmt.Errorf("-fano-c-open gives %d irreps; two-hole irrep %d "+
				"(1-based) needs a count", len(cfg.cOpen), h2+1)
		}
		open := cfg.cOpen[h2]
		if open > ng {
			return nil, adaptedFamily{}, st, fmt.Errorf("-fano-c-open: two-hole irrep %d has %d channels, "+
				"%d requested open", h2+1, ng, open)
		}
		var U backend.Mat
		cut := channelCut{Irrep: h2 + 1, Channels: ng, Open: open}
		if !block || overlap {
			if U, err = channelRotation(ssp, groups, gs, K, pair, &cut); err != nil {
				return nil, adaptedFamily{}, st, err
			}
		}
		nv := len(groups[gs[0]].rows)
		gBlocks := make([]fano.AdaptedBlock, nv)
		gaps := make([][2]float64, nv) // block basis: each particle's last open / first closed
		parallel.Chunks(nv, parallel.ChunkWorkers(nv), func(_, lo, hi int) {
			A := backend.NewMat(ng, ng)
			for j := lo; j < hi; j++ {
				rows := make([]int, ng)
				for x, gi := range gs {
					rows[x] = groups[gi].rows[j]
				}
				for x := range ng {
					for y := range ng {
						A.Set(x, y, M2.At(rows[x]-off, rows[y]-off))
					}
				}
				if block {
					vals, Uj := backend.Gonum{}.SymEig(A)
					if overlap {
						vals, Uj = openFirst(vals, Uj, U, open)
					}
					if open > 0 {
						gaps[j][0] = vals[open-1]
					}
					if open < ng {
						gaps[j][1] = vals[open]
					}
					gBlocks[j] = fano.AdaptedBlock{Rows: rows, U: Uj, Values: vals}
					continue
				}
				d := make([]float64, ng)
				for q := range ng {
					for x := range ng {
						var s float64
						for y := range ng {
							s += A.At(x, y) * U.At(y, q)
						}
						d[q] += U.At(x, q) * s
					}
				}
				gBlocks[j] = fano.AdaptedBlock{Rows: rows, U: U, Values: d}
			}
		})
		if block && !overlap {
			// Report the particle whose cut is narrowest: that is where the open set is
			// least well defined.
			best := math.Inf(1)
			for _, gp := range gaps {
				if open > 0 && open < ng && gp[1]-gp[0] < best {
					best = gp[1] - gp[0]
					cut.LastOpenEV, cut.FirstShutEV = gp[0]*hartreeToEV, gp[1]*hartreeToEV
				}
			}
		}
		st.Channels = append(st.Channels, cut)
		for _, bl := range gBlocks {
			for q, row := range bl.Rows {
				if q < open {
					class[row] = fano.ClassP
					st.AdaptedP++
				} else {
					class[row] = fano.ClassQ
					st.AdaptedQ++
				}
			}
		}
		blocks = append(blocks, gBlocks...)
	}
	slices.SortFunc(blocks, func(a, b fano.AdaptedBlock) int { return a.Rows[0] - b.Rows[0] })
	st.Blocks = len(blocks)
	for _, c := range st.Channels {
		fmt.Fprintf(os.Stderr, "adcgo: fano: scheme C: two-hole irrep %d: %d of %d channels open "+
			"(last open %.3f eV, first closed %.3f eV)\n", c.Irrep, c.Open, c.Channels, c.LastOpenEV, c.FirstShutEV)
	}
	ad, err := fano.NewAdapted(n, blocks)
	if err != nil {
		return nil, adaptedFamily{}, st, err
	}
	be := pmx.Backend()
	dv := pmx.Diagonal(be)
	pdiag := be.Download(dv)
	be.Free(dv)
	full, err := fano.NewAdaptedOperator(pmx, be, ad, pdiag)
	if err != nil {
		return nil, adaptedFamily{}, st, err
	}
	holes := func(row int) int { return len(ssp.Holes(row, nil)) }
	basis := map[string]string{"channel": "first-order two-hole channels",
		"block": "each particle's 2h1p block", "overlap": "each particle's 2h1p block, by open-channel weight"}[cBasis]
	desc := fmt.Sprintf("scheme C: lowest of %s, open %v per two-hole irrep; adapted 2h1p "+
		"states P %d, Q %d; 1h in Q; 3h2p by the hole rule [%s]", basis, cfg.cOpen, st.AdaptedP, st.AdaptedQ,
		base.Selector())
	part := fano.NewPartitionFromClasses(class, ssp.MainBlockSize(), holes, desc)
	return part, adaptedFamily{parent: ssp, full: full, sf: f}, st, nil
}

// channelRotation builds scheme C's channel basis for one particle irrep: K in the
// two-hole amplitudes of the first particle's 2h1p rows (one column per hole group, one
// matrix per particle spin orbital), diagonalized; cut records the open/closed energies
// and the caller's open count.
func channelRotation(ssp *sip.Space, groups []holeGroup, gs []int, K *mat.SymDense,
	pair func(a, b int) int, cut *channelCut) (backend.Mat, error) {
	ng := len(gs)
	amps := map[int]*mat.Dense{}
	for x, gi := range gs {
		terms, err := ssp.DetExpansion(groups[gi].rows[0])
		if err != nil {
			return backend.Mat{}, err
		}
		for _, t := range terms {
			if len(t.Holes) != 2 || len(t.Parts) != 1 {
				continue
			}
			X, ok := amps[t.Parts[0]]
			if !ok {
				X = mat.NewDense(K.SymmetricDim(), ng, nil)
				amps[t.Parts[0]] = X
			}
			p := pair(t.Holes[0], t.Holes[1])
			X.Set(p, x, X.At(p, x)+t.Coef)
		}
	}
	Hg := mat.NewSymDense(ng, nil)
	for _, X := range amps {
		var KX, XKX mat.Dense
		KX.Mul(K, X)
		XKX.Mul(X.T(), &KX)
		for x := range ng {
			for y := x; y < ng; y++ {
				Hg.SetSym(x, y, Hg.At(x, y)+0.5*(XKX.At(x, y)+XKX.At(y, x)))
			}
		}
	}
	var es mat.EigenSym
	if !es.Factorize(Hg, true) {
		return backend.Mat{}, fmt.Errorf("fano: scheme C: first-order two-hole matrix of "+
			"irrep %d did not diagonalize", cut.Irrep)
	}
	vals := es.Values(nil)
	var Ud mat.Dense
	es.VectorsTo(&Ud)
	U := backend.NewMat(ng, ng)
	for x := range ng {
		for q := range ng {
			U.Set(x, q, Ud.At(x, q))
		}
	}
	if cut.Open > 0 {
		cut.LastOpenEV = vals[cut.Open-1] * hartreeToEV
	}
	if cut.Open < ng {
		cut.FirstShutEV = vals[cut.Open] * hartreeToEV
	}
	if cut.Open > 0 && cut.Open < ng && (vals[cut.Open]-vals[cut.Open-1])*hartreeToEV < 0.05 {
		fmt.Fprintf(os.Stderr, "adcgo: fano: WARNING scheme C: two-hole irrep %d is cut between "+
			"channels %.3f and %.3f eV; a gap this small makes the open set ill-defined\n",
			cut.Irrep, cut.LastOpenEV, cut.FirstShutEV)
	}
	return U, nil
}

// openFirst reorders one particle's block eigenpairs (vals, Uj, ascending) so the open
// eigenvectors come first: the open with the largest weight sum_k<open (C^T Uj)_kq^2 on
// the open channels C (columns of chans, ascending), each part kept in energy order.
func openFirst(vals []float64, Uj, chans backend.Mat, open int) ([]float64, backend.Mat) {
	ng := len(vals)
	w := make([]float64, ng)
	for q := range ng {
		for k := range open {
			var o float64
			for x := range ng {
				o += chans.At(x, k) * Uj.At(x, q)
			}
			w[q] += o * o
		}
	}
	idx := make([]int, ng)
	for q := range idx {
		idx[q] = q
	}
	slices.SortStableFunc(idx, func(a, b int) int {
		switch {
		case w[a] > w[b]:
			return -1
		case w[a] < w[b]:
			return 1
		}
		return 0
	})
	sel := idx[:open]
	slices.Sort(sel)
	rest := slices.Clone(idx[open:])
	slices.Sort(rest)
	order := append(slices.Clone(sel), rest...)
	v := make([]float64, ng)
	U := backend.NewMat(ng, ng)
	for c, q := range order {
		v[c] = vals[q]
		for x := range ng {
			U.Set(x, c, Uj.At(x, q))
		}
	}
	return v, U
}

// firstOrderTwoHole is K_KL,MN = -(eps_K + eps_L) delta + <KL||MN> over the spin-orbital
// hole pairs K < L of the canonical occupied orbitals (2*orbital + spin, as in
// sip.DetTerm), packed row-major in K then L.
func firstOrderTwoHole(f sipFamily, eps []float64, nocc int) *mat.SymDense {
	nso := 2 * nocc
	type hp struct{ k, l int }
	var pairs []hp
	for k := range nso {
		for l := k + 1; l < nso; l++ {
			pairs = append(pairs, hp{k, l})
		}
	}
	np := len(pairs)
	// <KL|MN> = (km|ln) when K, M and L, N share spins, else 0.
	phys := func(K, L, M, N int) float64 {
		if K%2 != M%2 || L%2 != N%2 {
			return 0
		}
		return f.ints.Eri(K/2, M/2, L/2, N/2)
	}
	K := mat.NewSymDense(np, nil)
	parallel.Chunks(np, parallel.ChunkWorkers(np), func(_, lo, hi int) {
		for a := lo; a < hi; a++ {
			p := pairs[a]
			for b := a; b < np; b++ {
				q := pairs[b]
				v := phys(p.k, p.l, q.k, q.l) - phys(p.k, p.l, q.l, q.k)
				if a == b {
					v -= eps[p.k/2] + eps[p.l/2]
				}
				K.SetSym(a, b, v)
			}
		}
	})
	return K
}
