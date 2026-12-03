# shellcheck shell=bash
#
# The ROCm/HIP twin of cuda_kernels.sh. Sourced by a build or job script once ROCm and a Go
# new enough for go.mod are reachable:
#
#   . scripts/gpu/hip_kernels.sh && adcgo_hip_kernels || exit 1
#
# After it, `go build -tags hip` and `go test -tags hip` link in this shell. A hip build
# links the same four kernels as a cuda build, from the same sources: there is no HIP copy
# of them in either repository. goHPC's scripts/build_hip_kernels runs AMD's hipify-perl
# over each .cu, writes the translation beside it as <name>.hip.cpp and compiles that with
# hipcc into <name>.hip.o:
#
#   ADCgo's own   internal/adc/devkern/{adc4_kernels,adc2dip_kernels}.hip.o
#   goHPC's       backend/{tensor_kernels,bandeig_kernels}.hip.o
#
# goHPC is a tagged module in the read-only module cache, so it is copied once per version
# into .build/goHPC-<version>.hip, built there, and the build is pointed at the copy by a
# workspace file: GOWORK is exported, go.mod is not touched. A goHPC checkout that a go.work
# of your own already names is built in place.
#
# What the translation and the compile take from the environment is goHPC's business:
# ROCM_PATH, HIPIFY, HIPCC, HIP_CLANG_PATH, GOHPC_HIP_ARCH, GOHPC_HIPFLAGS (see its
# scripts/build_hip_kernels). Objects and translations are written under a unique name and
# renamed into place, so two builds at once do not see half of one.
#
# Exports GOWORK (when it made the copy) and GOHPC_DIR, as cuda_kernels.sh does.

adcgo_hip_kernels() {
    local root id gohpc ver copy tmp need
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)" || return 1
    id="${SLURM_JOB_ID:-$$}"

    command -v go >/dev/null 2>&1 || { echo "hip_kernels: go not found" >&2; return 1; }

    gohpc="$(cd "$root" && go list -m -f '{{.Dir}}' github.com/leiaSQ/goHPC)" || return 1
    [ -n "$gohpc" ] && [ -d "$gohpc/backend" ] || {
        echo "hip_kernels: could not locate github.com/leiaSQ/goHPC (got '$gohpc')" >&2
        return 1
    }
    [ -f "$gohpc/scripts/build_hip_kernels" ] || {
        echo "hip_kernels: the goHPC at $gohpc has no scripts/build_hip_kernels; the hip kernels need a newer goHPC" >&2
        return 1
    }
    if [ -w "$gohpc/backend" ]; then
        bash "$gohpc/scripts/build_hip_kernels" >/dev/null || return 1
    else
        ver="$(cd "$root" && go list -m -f '{{.Version}}' github.com/leiaSQ/goHPC)" || return 1
        copy="$root/.build/goHPC-$ver.hip"
        if [ ! -f "$copy/.built" ]; then
            mkdir -p "$root/.build" || return 1
            tmp="$copy.tmp.$id"
            rm -rf "$tmp"
            bash "$gohpc/scripts/build_hip_kernels" "$tmp" >/dev/null || {
                rm -rf "$tmp"
                echo "hip_kernels: building goHPC $ver's kernels failed" >&2
                return 1
            }
            touch "$tmp/.built"
            # Lost the race to another build: its copy is the same code, keep it.
            mv -T "$tmp" "$copy" 2>/dev/null || rm -rf "$tmp"
            [ -f "$copy/.built" ] || { echo "hip_kernels: no goHPC copy at $copy" >&2; return 1; }
        fi
        need="$(awk '/^go /{print $2; exit}' "$root/go.mod")"
        printf 'go %s\n\nuse (\n\t%s\n\t%s\n)\n' "$need" "$root" "$copy" > "$root/.build/go.work.$id" || return 1
        mv -f "$root/.build/go.work.$id" "$root/.build/go.work" || return 1
        GOWORK="$root/.build/go.work"
        export GOWORK
        gohpc="$copy"
    fi

    bash "$gohpc/scripts/build_hip_kernels" --kernels \
        "$root/internal/adc/devkern/adc4_kernels.cu" \
        "$root/internal/adc/devkern/adc2dip_kernels.cu" || {
        echo "hip_kernels: building ADCgo's kernels failed" >&2
        return 1
    }

    GOHPC_DIR="$gohpc"
    export GOHPC_DIR
    echo "goHPC     = $GOHPC_DIR"
    [ -n "${GOWORK:-}" ] && echo "GOWORK    = $GOWORK"
    return 0
}
