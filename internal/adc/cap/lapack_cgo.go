//go:build caplapack

package cap

/*
#cgo LDFLAGS: -llapack -lblas
#cgo linux LDFLAGS: -ldl
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dlfcn.h>
#include <stdlib.h>

// Thread control of whatever BLAS is linked, looked up at run time so that a reference
// BLAS (which has neither symbol) links just the same. It is called from inside each
// LAPACK wrapper, on the calling OS thread: OpenMP's thread count is a per-thread
// setting, and goroutines run on different OS threads, so setting it once from Go would
// not reach the threads that do the work.
static void cap_blas_threads(int n) {
	void (*f)(int) = (void (*)(int))dlsym(RTLD_DEFAULT, "openblas_set_num_threads");
	if (f) f(n);
	f = (void (*)(int))dlsym(RTLD_DEFAULT, "omp_set_num_threads");
	if (f) f(n);
}

// Fortran LAPACK, called directly: no LAPACKE and no header, so the binding does not
// depend on which LAPACKE version a system ships.
extern void zgeev_(const char *jobvl, const char *jobvr, const int *n, double *a, const int *lda,
                   double *w, double *vl, const int *ldvl, double *vr, const int *ldvr,
                   double *work, const int *lwork, double *rwork, int *info);
extern void dsyevd_(const char *jobz, const char *uplo, const int *n, double *a, const int *lda,
                    double *w, double *work, const int *lwork, int *iwork, const int *liwork, int *info);

static int cap_zgeev(int n, double *a, double *w, double *vr) {
	cap_blas_threads(1);
	int info = 0, lwork = -1, one = 1;
	double query[2];
	double *rwork = malloc(sizeof(double) * 2 * (size_t)n);
	if (!rwork) return -1000;
	zgeev_("N", "V", &n, a, &n, w, 0, &one, vr, &n, query, &lwork, rwork, &info);
	if (info != 0) { free(rwork); return info; }
	lwork = (int)query[0];
	double *work = malloc(sizeof(double) * 2 * (size_t)lwork);
	if (!work) { free(rwork); return -1000; }
	zgeev_("N", "V", &n, a, &n, w, 0, &one, vr, &n, work, &lwork, rwork, &info);
	free(work);
	free(rwork);
	return info;
}

static int cap_dsyevd(int n, double *a, double *w, int threads) {
	cap_blas_threads(threads);
	int info = 0, lwork = -1, liwork = -1, iq;
	double q;
	dsyevd_("V", "U", &n, a, &n, w, &q, &lwork, &iq, &liwork, &info);
	if (info != 0) return info;
	lwork = (int)q;
	liwork = iq;
	double *work = malloc(sizeof(double) * (size_t)lwork);
	int *iwork = malloc(sizeof(int) * (size_t)liwork);
	if (!work || !iwork) { free(work); free(iwork); return -1000; }
	dsyevd_("V", "U", &n, a, &n, w, work, &lwork, iwork, &liwork, &info);
	free(work);
	free(iwork);
	return info;
}
*/
import "C"

import (
	"fmt"
	"runtime"
	"sort"
	"unsafe"
)

func init() {
	diagonalize = diagonalizeLapack
	symEigDense = symEigLapack
	Engine = "LAPACK zgeev"
}

// diagonalizeLapack is diagonalize through zgeev on the n×n complex matrix itself.
func diagonalizeLapack(e, w []float64, eta float64) (eigen, error) {
	n := len(e)
	// column-major complex128; the matrix is symmetric, so the layout does not matter
	a := make([]complex128, n*n)
	for i := range n {
		for j := range n {
			a[j*n+i] = complex(0, -eta*w[i*n+j])
		}
		a[i*n+i] += complex(e[i], 0)
	}
	vals := make([]complex128, n)
	vr := make([]complex128, n*n)
	info := C.cap_zgeev(C.int(n), (*C.double)(unsafe.Pointer(&a[0])),
		(*C.double)(unsafe.Pointer(&vals[0])), (*C.double)(unsafe.Pointer(&vr[0])))
	if info != 0 {
		return eigen{}, fmt.Errorf("zgeev: info = %d", int(info))
	}
	order := make([]int, n)
	for k := range order {
		order[k] = k
	}
	sort.Slice(order, func(x, y int) bool { return real(vals[order[x]]) < real(vals[order[y]]) })
	out := eigen{vals: make([]complex128, n), v: make([]complex128, n*n)}
	for col, k := range order {
		out.vals[col] = vals[k]
		copy(out.v[col*n:(col+1)*n], vr[k*n:(k+1)*n]) // column k of the column-major vr
	}
	cNormalize(out.v, n)
	return out, nil
}

// symEigLapack is SymEig through dsyevd: ascending eigenvalues, eigenvectors in the
// columns of the returned n×n row-major matrix. a (row-major, symmetric) is overwritten.
func symEigLapack(a []float64, n int) ([]float64, []float64, error) {
	vals := make([]float64, n)
	info := C.cap_dsyevd(C.int(n), (*C.double)(unsafe.Pointer(&a[0])), (*C.double)(unsafe.Pointer(&vals[0])),
		C.int(runtime.GOMAXPROCS(0)))
	if info != 0 {
		return nil, nil, fmt.Errorf("dsyevd: info = %d", int(info))
	}
	// LAPACK left the eigenvectors column-major in a; transpose in place to row-major
	for i := range n {
		for j := range i {
			a[i*n+j], a[j*n+i] = a[j*n+i], a[i*n+j]
		}
	}
	return vals, a, nil
}
