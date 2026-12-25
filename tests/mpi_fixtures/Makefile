# Makefile for deterministic C, Fortran, and CUDA MPI test fixtures on `cl`
# Requires: `module load gnu12/12.3.0 openmpi/5.0.11` (and `gpu/cuda/12.3` for CUDA target)

NVCC    ?= $(shell command -v nvcc 2>/dev/null)
CFLAGS  := -g -O0 -fno-omit-frame-pointer -Wall -Wextra -std=c11

ifneq ($(CRAYPE_VERSION),)
# HPE Cray Programming Environment (e.g. `komondor`): compiler drivers link cray-mpich implicitly.
# `ftn` may be crayftn (PrgEnv-cray), which rejects GNU-only warning/frame-pointer flags.
MPICC   ?= cc
MPICXX  ?= CC
MPIFC   ?= ftn
ifeq ($(PE_ENV),CRAY)
FFLAGS  := -g -O0
else
FFLAGS  := -g -O0 -fno-omit-frame-pointer -Wall
endif
else
MPICC   ?= mpicc
MPICXX  ?= mpicxx
MPIFC   ?= mpifort
FFLAGS  := -g -O0 -fno-omit-frame-pointer -Wall
endif
BIN_DIR := bin

CPU_TARGETS := \
	$(BIN_DIR)/ring_c \
	$(BIN_DIR)/deadlock_p2p \
	$(BIN_DIR)/rank_outlier \
	$(BIN_DIR)/rank_segfault \
	$(BIN_DIR)/action_points \
	$(BIN_DIR)/hybrid_omp \
	$(BIN_DIR)/comm_topo \
	$(BIN_DIR)/rr_corrupt \
	$(BIN_DIR)/watch_demo \
	$(BIN_DIR)/memory_bugs \
	$(BIN_DIR)/halo_fortran \
	$(BIN_DIR)/array_decomp \
	$(BIN_DIR)/array_decomp_f \
	$(BIN_DIR)/compare_stencil \
	$(BIN_DIR)/step_diverge \
	$(BIN_DIR)/bench_scale \
	$(BIN_DIR)/bench_step \
	$(BIN_DIR)/init_time \
	$(BIN_DIR)/slow_init \
	$(BIN_DIR)/silent_decomp \
	$(BIN_DIR)/silent_outparam \
	$(BIN_DIR)/collective_site \
	$(BIN_DIR)/nbx_tag_reuse \
	$(BIN_DIR)/prov_null \
	$(BIN_DIR)/raise_unwind \
	$(BIN_DIR)/silent_lib

CUDA_TARGET := $(BIN_DIR)/vecadd_cuda_mpi

.PHONY: all cpu cuda clean

all: cpu
ifneq ($(NVCC),)
all: cuda
endif

cpu: $(CPU_TARGETS)

cuda: $(CUDA_TARGET)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(BIN_DIR)/ring_c: ring_c.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/deadlock_p2p: deadlock_p2p.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/rank_outlier: rank_outlier.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $< -lm

$(BIN_DIR)/rank_segfault: rank_segfault.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/action_points: action_points.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -D_DEFAULT_SOURCE -o $@ $<

$(BIN_DIR)/watch_demo: watch_demo.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/rr_corrupt: rr_corrupt.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/comm_topo: comm_topo.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/hybrid_omp: hybrid_omp.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -fopenmp -o $@ $<

$(BIN_DIR)/memory_bugs: memory_bugs.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/array_decomp: array_decomp.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $< -lm

$(BIN_DIR)/compare_stencil: compare_stencil.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/step_diverge: step_diverge.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/bench_scale: bench_scale.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/bench_step: bench_step.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/init_time: init_time.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/slow_init: slow_init.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/array_decomp_f: array_decomp_f.f90 | $(BIN_DIR)
	$(MPIFC) $(FFLAGS) -J$(BIN_DIR) -o $@ $<

$(BIN_DIR)/halo_fortran: halo_fortran.f90 | $(BIN_DIR)
	$(MPIFC) $(FFLAGS) -J$(BIN_DIR) -o $@ $<

$(BIN_DIR)/vecadd_cuda_mpi: vecadd_cuda_mpi.cu | $(BIN_DIR)
	$(NVCC) -ccbin $(MPICXX) -g -G -O0 -Xcompiler -fno-omit-frame-pointer -o $@ $<

clean:
	rm -rf $(BIN_DIR)

$(BIN_DIR)/silent_decomp: silent_decomp.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $< -lm

$(BIN_DIR)/silent_outparam: silent_outparam.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $< -lm

$(BIN_DIR)/collective_site: collective_site.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/nbx_tag_reuse: nbx_tag_reuse.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/prov_null: prov_null.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(BIN_DIR)/raise_unwind: raise_unwind.c | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

# WI-076: the application's code in a shared library next to a thin executable (found through $ORIGIN)
$(BIN_DIR)/libsilentcore.so: silent_lib_core.c silent_lib.h | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -fPIC -shared -o $@ silent_lib_core.c

$(BIN_DIR)/silent_lib: silent_lib_main.c silent_lib.h $(BIN_DIR)/libsilentcore.so | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ silent_lib_main.c -L$(BIN_DIR) -lsilentcore -Wl,-rpath,'$$ORIGIN' -lm
