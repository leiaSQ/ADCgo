#!/bin/bash
# The GEMM route of the Mode B banded eigensolve on one GPU: device parity against the host
# reference at small shapes, then stage-by-stage timing at a production shape.
#
#   sbatch scripts/gpu/eigensolver_gemm.sbatch                      # the production DIP shape
#   EIGGEMM_SHAPE='200,300,32;200,300,8' sbatch scripts/gpu/eigensolver_gemm.sbatch
#
# EIGGEMM_SHAPE is a ;-separated list of blocks,b,b2: Krylov blocks, block width, and the
# half-bandwidth stage 1 narrows to. The projected matrix has dim = blocks*b and half-bandwidth 2b-1.
#SBATCH --account=bw22i008
#SBATCH --job-name=eig-gemm
#SBATCH --partition=gpu-single
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gres=gpu:H200:1
#SBATCH --mem=120gb
#SBATCH --time=04:00:00
#SBATCH --output=eig-gemm-%j.out
set -u
root=${ADCGO_ROOT:-$(cd "$(dirname "$0")/../.." 2>/dev/null && pwd)}
[ -f "$root/go.mod" ] || root=${SLURM_SUBMIT_DIR:?run from the repository root}
cd "$root"
pre_go=$(command -v go)
module load compiler/gnu/11.3 devel/cuda/13.2 2>/dev/null || true
export PATH="$(dirname "$pre_go"):$PATH"
export CUDA_HOME=${CUDA_INSTALL_PATH:-/opt/bwhpc/common/devel/cuda/13.2.1}
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export CGO_CFLAGS="-I$CUDA_HOME/include"
export CGO_LDFLAGS="-L$CUDA_HOME/lib64 -lcudart -lcublas -lcusolver"
export GOMAXPROCS=${SLURM_CPUS_PER_TASK:-32}
export EIGGEMM_SHAPE=${EIGGEMM_SHAPE:-200,600,32}
echo "host=$(hostname) date=$(date -Is) GOMAXPROCS=$GOMAXPROCS EIGGEMM_SHAPE=$EIGGEMM_SHAPE"
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv,noheader
. "$root/scripts/gpu/cuda_kernels.sh" && adcgo_cuda_kernels || exit 1
echo "#begin<parity>"
go test -tags cuda -count=1 ./internal/adc/lanczos/ -run 'TestGPUEigenGemmParity' -timeout 20m
echo "#end<parity> rc=$?"
echo "#begin<timing>"
go test -tags cuda -count=1 -v ./internal/adc/lanczos/ -run 'TestGPUEigenGemmTiming' -timeout 230m
echo "#end<timing> rc=$?"
