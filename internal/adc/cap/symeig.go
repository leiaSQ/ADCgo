package cap

import (
	"fmt"

	"gonum.org/v1/gonum/mat"
)

// symEigDense is the real symmetric eigensolver SymEig uses: gonum by default, LAPACK's
// dsyevd under the caplapack build tag.
var symEigDense = symEigGonum

// SymEig diagonalizes the n×n row-major symmetric matrix a (which it may overwrite):
// ascending eigenvalues, eigenvectors in the columns of the returned row-major matrix.
// It exists so that a -cap run on a few thousand configurations does not wait on the
// pure-Go eigensolver when LAPACK is linked.
func SymEig(a []float64, n int) ([]float64, []float64, error) {
	if len(a) != n*n {
		return nil, nil, fmt.Errorf("cap: SymEig: %d entries for n = %d", len(a), n)
	}
	return symEigDense(a, n)
}

func symEigGonum(a []float64, n int) ([]float64, []float64, error) {
	var es mat.EigenSym
	if !es.Factorize(mat.NewSymDense(n, a), true) {
		return nil, nil, fmt.Errorf("cap: symmetric eigendecomposition did not converge")
	}
	var v mat.Dense
	es.VectorsTo(&v)
	out := make([]float64, n*n)
	for i := range n {
		for j := range n {
			out[i*n+j] = v.At(i, j)
		}
	}
	return es.Values(nil), out, nil
}
