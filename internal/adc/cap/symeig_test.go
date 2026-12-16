package cap

// symEig is the tests' real symmetric eigensolver.
func symEig(a []float64, n int) ([]float64, []float64) {
	cp := append([]float64(nil), a...)
	vals, vecs, err := SymEig(cp, n)
	if err != nil {
		panic(err)
	}
	return vals, vecs
}
