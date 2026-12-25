use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let crash_src = manifest_dir.join("../../shims/crash_guard/crash_guard.c");
    println!("cargo:rerun-if-changed={}", crash_src.display());

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" || !crash_src.is_file() {
        return;
    }

    // Place `libmpidbg_crash_guard.so` alongside `mpidbg-daemon` in `target/<profile>/`
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    // `OUT_DIR` is `target/<profile>/build/mpidbg-daemon-<hash>/out` (older Cargo) or
    // `target/<profile>/build/mpidbg-daemon/<hash>/out` (newer Cargo's build-dir layout): the profile
    // dir is the parent of the `build` ancestor, not a fixed number of levels up.
    let profile_dir = out_dir
        .ancestors()
        .find(|a| a.file_name().is_some_and(|n| n == "build"))
        .and_then(|a| a.parent())
        .map(PathBuf::from)
        .unwrap_or_else(|| out_dir.clone());
    let out_so = profile_dir.join("libmpidbg_crash_guard.so");
    // Re-run when the output is missing: CI caches (Swatinem/rust-cache) keep this script's
    // fingerprint but drop loose files in `target/<profile>/`, which silently disabled crash_guard.
    println!("cargo:rerun-if-changed={}", out_so.display());

    let cc = env::var("CC").unwrap_or_else(|_| "gcc".to_string());
    let status = Command::new(&cc)
        .args([
            "-std=c11",
            "-O2",
            "-g",
            "-fno-omit-frame-pointer",
            "-fPIC",
            "-shared",
            "-Wall",
            "-Wextra",
            crash_src.to_str().expect("utf8 path"),
            "-o",
            out_so.to_str().expect("utf8 out path"),
            "-ldl",
        ])
        .status();

    match status {
        Ok(st) if st.success() => {}
        Ok(st) => panic!("Failed compiling crash_guard.c with `{cc}`: exit {st}"),
        Err(e) => panic!("Failed invoking `{cc}` to build crash_guard.c: {e}"),
    }
    backdate(&out_so);

    // WI-018 heap tracker shim (`libmpidbg_heap_tracker.so`), loaded only with `run --heap`.
    let heap_src = manifest_dir.join("../../shims/heap_tracker/heap_tracker.c");
    println!("cargo:rerun-if-changed={}", heap_src.display());
    if heap_src.is_file() {
        let heap_so = profile_dir.join("libmpidbg_heap_tracker.so");
        println!("cargo:rerun-if-changed={}", heap_so.display());
        let st = Command::new(&cc)
            .args([
                "-std=c11",
                "-O2",
                "-g",
                "-fno-omit-frame-pointer",
                "-fPIC",
                "-shared",
                "-Wall",
                "-Wextra",
                // pthread_atfork is in libpthread before glibc 2.34 (Rocky 8, SLES 15)
                "-pthread",
                heap_src.to_str().expect("utf8 path"),
                "-o",
                heap_so.to_str().expect("utf8 out path"),
                "-ldl",
            ])
            .status();
        match st {
            Ok(st) if st.success() => {}
            Ok(st) => panic!("Failed compiling heap_tracker.c with `{cc}`: exit {st}"),
            Err(e) => panic!("Failed invoking `{cc}` to build heap_tracker.c: {e}"),
        }
        backdate(&heap_so);

        // WI-085: static-link archive (`libmpidbg_heap_tracker_static.a`) for statically linked
        // or no-LD_PRELOAD executables using `-Wl,--wrap=malloc,...`.
        let heap_obj = out_dir.join("heap_tracker_static.o");
        let heap_a = profile_dir.join("libmpidbg_heap_tracker_static.a");
        println!("cargo:rerun-if-changed={}", heap_a.display());
        let st_obj = Command::new(&cc)
            .args([
                "-std=c11",
                "-O2",
                "-g",
                "-fno-omit-frame-pointer",
                "-DMPIDBG_STATIC_WRAP",
                "-Wall",
                "-Wextra",
                "-c",
                heap_src.to_str().expect("utf8 path"),
                "-o",
                heap_obj.to_str().expect("utf8 obj path"),
            ])
            .status();
        match st_obj {
            Ok(st) if st.success() => {}
            Ok(st) => panic!("Failed compiling static heap_tracker.c with `{cc}`: exit {st}"),
            Err(e) => panic!("Failed invoking `{cc}` to build static heap_tracker.c: {e}"),
        }
        let ar = env::var("AR").unwrap_or_else(|_| "ar".to_string());
        let st_ar = Command::new(&ar)
            .args([
                "rcs",
                heap_a.to_str().expect("utf8 archive path"),
                heap_obj.to_str().expect("utf8 obj path"),
            ])
            .status();
        match st_ar {
            Ok(st) if st.success() => {}
            Ok(st) => {
                panic!("Failed archiving libmpidbg_heap_tracker_static.a with `{ar}`: exit {st}")
            }
            Err(e) => panic!("Failed invoking `{ar}`: {e}"),
        }
        backdate(&heap_a);
    }
}

/// Sets the file's mtime to the epoch so cargo's `rerun-if-changed` on it only fires when the file
/// is missing, not on every build (a freshly written output is otherwise newer than the script run).
fn backdate(path: &std::path::Path) {
    if let Ok(f) = std::fs::File::options().write(true).open(path) {
        let _ = f.set_modified(std::time::SystemTime::UNIX_EPOCH);
    }
}
