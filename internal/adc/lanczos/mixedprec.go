package lanczos

// mixedprec.go — the correction solves of a mixed-precision block Davidson.
//
// A reduced-precision matrix-vector unit cannot carry a whole eigensolve: with every apply
// at 8 effective bits the Ritz values themselves are wrong by electron volts (the
// ADCGO_QUANT sweeps). What it can carry is the part of the solve whose result is only a
// search direction. SolveDavidson needs the operator in two places:
//
//   - the images W = M·B of the basis, from which the Rayleigh-Ritz matrix and the residual
//     R = W·s − θ·B·s are formed. These decide the answer and its convergence gate, so they
//     stay float64;
//   - the correction t_k that extends the basis. Davidson-Liu takes t = r/(θ − D), which
//     costs no apply. Jacobi-Davidson (Sleijpen & van der Vorst, SIAM J. Matrix Anal. Appl.
//     17, 401 (1996)) solves (I − uuᵀ)(M − θ)(I − uuᵀ) t = −r, t ⊥ u, approximately, which
//     costs one apply per inner step and buys a much better direction: fewer outer
//     iterations, hence fewer float64 applies.
//
// The second place is where the unit goes: this file's model of one (quantize.go), or the
// backend's own (unit=backend), in which case the operator's block products of these
// applies, and only of these, are carried out by that unit. Each correction equation is solved by
// preconditioned MINRES (Paige & Saunders, SIAM J. Numer. Anal. 12, 617 (1975); the
// recurrence is minres.go's) with the applies inside it carried out by the reduced-precision
// model, all unconverged roots advancing together so that one inner step is one block
// apply, the product an accelerator is built for. The projections, the shift by θ and the
// preconditioner |D − θ| + innerShift are elementwise or rank-one float64 work on the host.
//
// What makes this safe is that nothing the unit returns is trusted. A poor correction
// still enters an orthonormal basis whose images are exact, so the Ritz values remain
// upper bounds and the residual gate is unchanged; the only cost of a bad inner solve is a
// wasted float64 apply. To bound that cost, a root whose residual did not fall by
// innerGain after a unit correction takes the Davidson-Liu correction on the next
// iteration, so a unit that contributes nothing degrades the solve to (at worst) plain
// Davidson at half speed rather than stalling it.
//
// The solver's vectors live on the host: ten n×nw float64 panels. That is 34 MB for a
// 112,120-row sector at 30 roots and 30 GB for a 10^7-row one, which is the size at which
// this experimental path stops being usable as written.

import (
	"fmt"
	"math"

	"github.com/leiaSQ/ADCgo/internal/adc/parallel"
	"github.com/leiaSQ/goHPC/backend"
)

const (
	// innerShift regularizes the correction preconditioner |D − θ| + innerShift (a.u.), the
	// same form and value as jd.go's.
	innerShift = 1e-2
	// innerRTol ends a column's MINRES once its preconditioned residual has fallen by this
	// factor. A correction is a direction; solving it further spends unit applies on bits
	// the outer iteration does not use.
	innerRTol = 1e-3
	// innerGain is the residual reduction a unit correction has to deliver for the root to
	// keep using the unit on the next iteration.
	innerGain = 0.7
)

// InnerStats counts the work of the reduced-precision correction solves of one solve.
type InnerStats struct {
	Calls    int // block applies issued to the unit
	Cols     int // columns carried by those applies
	Solves   int // correction equations handed to the unit
	Fallback int // corrections taken from Davidson-Liu instead: no gain last time, or an unusable solution
}

// innerSolver solves the correction equations of a block of Ritz pairs with the operator
// applies carried out at reduced precision.
type innerSolver struct {
	q    *quantOp // the quantizer, its staging helpers and the apply counter
	op   Operator // the float64 operator the unit model is built on
	be   backend.Backend
	cfg  QuantConfig
	n    int
	diag []float64 // diag(M), host

	in, out backend.Vector // n×cap resident panels: what the unit is given and returns
	cap     int

	// unit is the backend's own reduced-precision unit (cfg.Unit), nil for the model.
	unit reducedUnit

	// Host panels, n×cap column-major. pin is the projected MINRES vector the unit is
	// asked to multiply, enc its encoded (quantized) form, pout the product.
	x, y, v, pin, pout, enc []float64
	// The MINRES three-term state is rotated by swapping column views, not by copying.
	r1, r2, w, w1, w2 [][]float64

	stats InnerStats
}

// reducedUnit is the switch of a backend that has a reduced-precision unit beside its
// float64 arithmetic (goHPC's photonic.Backend): while it is on, the products with the
// operator's uploaded blocks are the unit's. Reduced returns the previous setting.
type reducedUnit interface {
	Reduced(on bool) (was bool)
}

// newInnerSolver returns the correction solver for cfg, or nil when cfg leaves the
// corrections to Davidson-Liu (Inner == 0). cols is the widest block it will be given.
func newInnerSolver(op Operator, be backend.Backend, cfg QuantConfig, diag []float64, cols int) *innerSolver {
	if cfg.Inner <= 0 {
		return nil
	}
	var unit reducedUnit
	if cfg.Unit {
		u, ok := be.(reducedUnit)
		if !ok {
			// Carrying on in float64 would be reported as the unit's result.
			panic(fmt.Sprintf("lanczos: ADCGO_QUANT: unit=backend, but backend %T has no reduced-precision unit (use -backend bfloat16, or qant)", be))
		}
		unit = u
	}
	n := op.Size()
	s := &innerSolver{
		q: newQuantOp(op, be, cfg), op: op, be: be, cfg: cfg, n: n, diag: diag, cap: cols, unit: unit,
		in: be.Alloc(n * cols), out: be.Alloc(n * cols),
		x: make([]float64, n*cols), y: make([]float64, n*cols), v: make([]float64, n*cols),
		pin: make([]float64, n*cols), pout: make([]float64, n*cols), enc: make([]float64, n*cols),
	}
	views := func() [][]float64 {
		buf := make([]float64, n*cols)
		vs := make([][]float64, cols)
		for a := range vs {
			vs[a] = buf[a*n : (a+1)*n]
		}
		return vs
	}
	s.r1, s.r2, s.w, s.w1, s.w2 = views(), views(), views(), views(), views()
	return s
}

// release frees the resident panels. Safe on a nil solver.
func (s *innerSolver) release() {
	if s == nil {
		return
	}
	s.be.Free(s.in)
	s.be.Free(s.out)
	s.q.Release()
}

// innerCol is the scalar MINRES state of one correction equation.
type innerCol struct {
	u     []float64 // the Ritz vector the equation is projected against (unit norm)
	theta float64
	beta1 float64 // preconditioned norm of the right-hand side
	oldb  float64
	beta  float64
	dbar  float64
	epsln float64
	phib  float64
	cs    float64
	sn    float64
	done  bool
	steps int
}

// correct replaces the columns sel of cor — n×len(unc), column-major, holding the
// normalized Davidson-Liu corrections on entry — by the unit's normalized solution of the
// correction equation of root unc[sel[i]]. ritz and resid are the n×nw Ritz vectors and
// residuals of the current iteration on the host. ok[i] reports whether column sel[i] was
// replaced; a column whose solve produced nothing usable keeps its Davidson-Liu content.
func (s *innerSolver) correct(cor []float64, sel, unc []int, theta, ritz, resid []float64) (ok []bool) {
	n, nc := s.n, len(sel)
	ok = make([]bool, nc)
	if nc == 0 {
		return ok
	}
	if nc > s.cap {
		panic("lanczos: correction block wider than the inner solver was sized for")
	}
	s.stats.Solves += nc
	cols := make([]innerCol, nc)
	col := func(p []float64, a int) []float64 { return p[a*n : (a+1)*n] }

	// Start: r1 = r2 = b = −r (projected: r ⊥ u only to round-off), y = K⁻¹b, x = 0.
	parallel.Chunks(nc, parallel.ChunkWorkers(nc), func(_, a0, a1 int) {
		for a := a0; a < a1; a++ {
			k := unc[sel[a]]
			c := &cols[a]
			c.u, c.theta = ritz[k*n:(k+1)*n], theta[k]
			r1, y := s.r1[a], col(s.y, a)
			src := resid[k*n : (k+1)*n]
			for i := range r1 {
				r1[i] = -src[i]
			}
			projectOut(r1, c.u)
			s.precond(y, r1, c)
			copy(s.r2[a], r1)
			clear(col(s.x, a))
			clear(s.w[a])
			clear(s.w1[a])
			clear(s.w2[a])
			b1 := dot(r1, y)
			if !(b1 > 0) || math.IsInf(b1, 0) { // zero residual, or a broken one
				c.done = true
				continue
			}
			c.beta1 = math.Sqrt(b1)
			c.beta, c.phib, c.cs = c.beta1, c.beta1, -1
		}
	})

	epsMach := math.Nextafter(1, 2) - 1
	act := make([]int, 0, nc)
	for itn := 1; itn <= s.cfg.Inner; itn++ {
		act = act[:0]
		for a := range cols {
			if !cols[a].done {
				act = append(act, a)
			}
		}
		if len(act) == 0 {
			break
		}
		na := len(act)

		// v = y/β, and the vector the unit multiplies: P·v.
		parallel.Chunks(na, parallel.ChunkWorkers(na), func(_, j0, j1 int) {
			for j := j0; j < j1; j++ {
				a := act[j]
				c := &cols[a]
				v, y, pin := col(s.v, a), col(s.y, a), col(s.pin, a)
				f := 1 / c.beta
				for i := range v {
					v[i] = f * y[i]
				}
				copy(pin, v)
				projectOut(pin, c.u)
			}
		})

		s.apply(act)

		parallel.Chunks(na, parallel.ChunkWorkers(na), func(_, j0, j1 int) {
			for j := j0; j < j1; j++ {
				a := act[j]
				c := &cols[a]
				c.steps = itn
				v, y, pin, pout, x := col(s.v, a), col(s.y, a), col(s.pin, a), col(s.pout, a), col(s.x, a)

				// y = P (M̃ − θ) P v
				for i := range y {
					y[i] = pout[i] - c.theta*pin[i]
				}
				projectOut(y, c.u)

				if itn >= 2 {
					f := c.beta / c.oldb
					r1 := s.r1[a]
					for i := range y {
						y[i] -= f * r1[i]
					}
				}
				alfa := dot(v, y)
				f := alfa / c.beta
				r2 := s.r2[a]
				for i := range y {
					y[i] -= f * r2[i]
				}
				s.r1[a], s.r2[a] = s.r2[a], s.r1[a]
				r2 = s.r2[a]
				copy(r2, y)
				s.precond(y, r2, c)
				c.oldb = c.beta
				// K⁻¹ = P·diag·P is positive semidefinite exactly, whatever the unit
				// returned; a negative value here is round-off on a vector in its null space.
				bb := math.Max(dot(r2, y), 0)
				c.beta = math.Sqrt(bb)

				oldeps := c.epsln
				delta := c.cs*c.dbar + c.sn*alfa
				gbar := c.sn*c.dbar - c.cs*alfa
				c.epsln = c.sn * c.beta
				c.dbar = -c.cs * c.beta
				gamma := math.Max(math.Hypot(gbar, c.beta), epsMach)
				c.cs, c.sn = gbar/gamma, c.beta/gamma
				phi := c.cs * c.phib
				c.phib = c.sn * c.phib

				denom := 1 / gamma
				s.w1[a], s.w2[a], s.w[a] = s.w2[a], s.w[a], s.w1[a]
				w, w1, w2 := s.w[a], s.w1[a], s.w2[a]
				for i := range w {
					w[i] = (v[i] - oldeps*w1[i] - delta*w2[i]) * denom
					x[i] += phi * w[i]
				}
				rel := c.phib / c.beta1
				if rel <= innerRTol || c.beta == 0 || math.IsNaN(rel) || math.IsInf(rel, 0) {
					c.done = true
				}
			}
		})
	}

	// t = P·x, normalized like the Davidson-Liu correction it replaces.
	parallel.Chunks(nc, parallel.ChunkWorkers(nc), func(_, a0, a1 int) {
		for a := a0; a < a1; a++ {
			c := &cols[a]
			if c.steps == 0 {
				continue
			}
			x := col(s.x, a)
			projectOut(x, c.u)
			nrm := math.Sqrt(dot(x, x))
			if !(nrm > 0) || math.IsInf(nrm, 0) {
				continue
			}
			dst := cor[sel[a]*n : (sel[a]+1)*n]
			f := 1 / nrm
			for i := range dst {
				dst[i] = f * x[i]
			}
			ok[a] = true
		}
	})
	for _, good := range ok {
		if !good {
			s.stats.Fallback++
		}
	}
	return ok
}

// apply sets pout[a] = M̃·pin[a] for the columns a in act, as one block apply of the
// reduced-precision unit: the columns are packed, encoded at the input precision,
// multiplied by the float64 operator, and read out at the output precision (with noise).
// Under DiagHost the unit's share is (M − D)·x and D·x is added on the host from the
// unencoded input.
func (s *innerSolver) apply(act []int) {
	n, na := s.n, len(act)
	call := s.q.applies.Add(1)
	s.stats.Calls++
	s.stats.Cols += na

	enc := s.enc[:n*na]
	parallel.Chunks(na, parallel.ChunkWorkers(na), func(_, j0, j1 int) {
		for j := j0; j < j1; j++ {
			copy(enc[j*n:(j+1)*n], s.pin[act[j]*n:(act[j]+1)*n])
		}
	})
	model := s.cfg.Bits > 0
	if model && s.cfg.In {
		s.q.quantize(enc, n, na, call, false)
	}
	in := backend.BlockView{V: s.in.Slice(0, n*na), Rows: n, Cols: na, Ld: n}
	out := backend.BlockView{V: s.out.Slice(0, n*na), Rows: n, Cols: na, Ld: n}
	s.q.writeVec(in.V, enc)
	if s.unit != nil {
		was := s.unit.Reduced(true)
		s.op.ApplyBlock(out, in)
		s.unit.Reduced(was)
	} else {
		s.op.ApplyBlock(out, in)
	}

	res := s.q.stage(n * na)
	s.q.readPanel(out, res)
	if s.cfg.DiagHost {
		parallel.Chunks(na, parallel.ChunkWorkers(na), func(_, j0, j1 int) {
			for j := j0; j < j1; j++ {
				r, e := res[j*n:(j+1)*n], enc[j*n:(j+1)*n]
				for i := range r {
					r[i] -= s.diag[i] * e[i]
				}
			}
		})
	}
	if model && s.cfg.Out {
		s.q.quantize(res, n, na, call, true)
	}
	parallel.Chunks(na, parallel.ChunkWorkers(na), func(_, j0, j1 int) {
		for j := j0; j < j1; j++ {
			a := act[j]
			r, pin, pout := res[j*n:(j+1)*n], s.pin[a*n:(a+1)*n], s.pout[a*n:(a+1)*n]
			if s.cfg.DiagHost {
				for i := range pout {
					pout[i] = r[i] + s.diag[i]*pin[i]
				}
			} else {
				copy(pout, r)
			}
		}
	})
}

// precond sets dst = P·(|D − θ| + innerShift)⁻¹·P·src for column c's projector.
func (s *innerSolver) precond(dst, src []float64, c *innerCol) {
	copy(dst, src)
	projectOut(dst, c.u)
	for i := range dst {
		dst[i] /= math.Abs(s.diag[i]-c.theta) + innerShift
	}
	projectOut(dst, c.u)
}

// projectOut removes from v its component along the unit vector u.
func projectOut(v, u []float64) {
	f := dot(u, v)
	for i := range v {
		v[i] -= f * u[i]
	}
}
