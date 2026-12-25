MPICC ?= $(shell if [ -n "$$CRAYPE_VERSION" ]; then echo cc; else echo mpicc; fi)
CFLAGS ?= -g -O0 -fno-omit-frame-pointer -Wall

BINS = \
	bin/tb01_aspect_raii_barrier \
	bin/tb02_mfem_hypre_col_oob \
	bin/tb05_lammps_err_truncate \
	bin/tb06_palace_loss_hang \
	bin/tb07_underworld_dtype_mismatch \
	bin/mbb_pt2pt_deadlock \
	bin/mbb_correct_halo

all: $(BINS)

bin/%: %.c
	@mkdir -p bin
	$(MPICC) $(CFLAGS) $< -o $@

clean:
	rm -rf bin
