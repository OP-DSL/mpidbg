# Standalone Makefile for `libmpidbg_crash_guard.so` (also built automatically by `mpidbg-daemon/build.rs` on Linux).
CC      ?= gcc
CFLAGS  := -std=c11 -O2 -g -fno-omit-frame-pointer -fPIC -Wall -Wextra
LDFLAGS := -shared -ldl

OUT_SO  ?= libmpidbg_crash_guard.so

.PHONY: all clean

all: $(OUT_SO)

$(OUT_SO): crash_guard.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f $(OUT_SO)
