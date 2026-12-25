//! End-to-end live integration tests driving `/usr/bin/gdb` (`GDB/MI2`) against
//! compiled C (`gcc`) and Fortran 90 (`gfortran`) targets, plus crash-containment testing.

use mpidbg_gdbmi::{GdbAsyncEvent, GdbConfig, GdbError, GdbSession};
use mpidbg_protocol::{BreakSpec, StopReason};
use std::path::PathBuf;
use std::process::Command;
use std::time::Duration;
use tokio::sync::broadcast;
use tokio::time::timeout;

fn temp_test_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mpidbg_gdbmi_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir temp");
    dir
}

async fn wait_for_stop(
    rx: &mut broadcast::Receiver<GdbAsyncEvent>,
) -> (StopReason, Option<mpidbg_protocol::StackFrameWire>) {
    timeout(Duration::from_secs(10), async {
        loop {
            match rx.recv().await {
                Ok(GdbAsyncEvent::Stopped { reason, frame, .. }) => return (reason, frame),
                Ok(_) => continue,
                Err(e) => panic!("event channel closed while awaiting stop: {e}"),
            }
        }
    })
    .await
    .expect("timed out waiting for GDB *stopped event")
}

#[tokio::test]
async fn debugs_c_launch_break_step_eval_memread_and_attach() {
    let dir = temp_test_dir("c_suite");
    let src = dir.join("sample.c");
    let bin = dir.join("sample_bin");

    std::fs::write(
        &src,
        r#"
#include <stdint.h>
#include <string.h>
#include <unistd.h>

static int compute_sum(int a, int b) {
    uint8_t magic[4] = {0xde, 0xad, 0xbe, 0xef};
    int total = a + b + (int)magic[0];
    return total;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "--spin") == 0) {
        volatile int hold = 1;
        while (hold) {
            usleep(10000);
        }
        return 0;
    }
    int res = compute_sum(10, 32);
    return (res > 0) ? 0 : 1;
}
"#,
    )
    .unwrap();

    let status = Command::new("gcc")
        .args([
            "-g",
            "-O0",
            "-fno-omit-frame-pointer",
            src.to_str().unwrap(),
            "-o",
            bin.to_str().unwrap(),
        ])
        .status()
        .expect("invoke gcc");
    assert!(status.success(), "gcc compilation failed");

    // Part A: Launch, breakpoint, stack frames, locals, eval, memory read, step, exit
    let gdb = GdbSession::spawn(GdbConfig::default())
        .await
        .expect("spawn gdb");
    let mut events = gdb.subscribe();

    gdb.file_exec_and_symbols(&bin).await.unwrap();
    let (bkpt_num, _) = gdb
        .break_insert(&BreakSpec {
            id: 1,
            location: "sample.c:9".to_string(), // `return total;` after `total` and `magic` initialized
            condition: None,
            temporary: false,
            kind: Default::default(),
        })
        .await
        .unwrap();
    assert!(bkpt_num >= 1);

    gdb.exec_run().await.unwrap();
    let (reason, top) = wait_for_stop(&mut events).await;
    assert_eq!(reason, StopReason::BreakpointHit { bkpt_id: bkpt_num });
    assert_eq!(top.unwrap().func, "compute_sum");

    let frames = gdb.stack_list_frames(None, None).await.unwrap();
    assert!(frames.len() >= 2);
    assert_eq!(frames[0].func, "compute_sum");
    assert_eq!(frames[1].func, "main");

    let vars = gdb.stack_list_variables().await.unwrap();
    assert!(vars
        .iter()
        .any(|v| v.name == "a" && v.value.as_deref() == Some("10")));
    assert!(vars
        .iter()
        .any(|v| v.name == "b" && v.value.as_deref() == Some("32")));

    let sum_str = gdb.evaluate_expression("a + b").await.unwrap();
    assert_eq!(sum_str, "42");

    let magic_addr_str = gdb
        .evaluate_expression("(unsigned long long)&magic[0]")
        .await
        .unwrap();
    let magic_addr: u64 = magic_addr_str
        .split_whitespace()
        .next()
        .unwrap()
        .parse()
        .unwrap();
    let bytes = gdb.read_memory_bytes(magic_addr, 4).await.unwrap();
    assert_eq!(bytes, vec![0xde, 0xad, 0xbe, 0xef]);

    gdb.exec_finish().await.unwrap();
    let (fin_reason, fin_frame) = wait_for_stop(&mut events).await;
    assert_eq!(fin_reason, StopReason::EndSteppingRange);
    assert_eq!(fin_frame.unwrap().func, "main");

    gdb.exec_continue().await.unwrap();
    let (exit_reason, _) = wait_for_stop(&mut events).await;
    assert_eq!(exit_reason, StopReason::ExitedNormally);
    gdb.shutdown().await.unwrap();

    // Part B: Live attach & clean detach on an external running PID
    let mut spinner = Command::new(&bin)
        .arg("--spin")
        .spawn()
        .expect("spawn spinner");
    tokio::time::sleep(Duration::from_millis(80)).await;

    let gdb_attach = GdbSession::spawn(GdbConfig::default()).await.unwrap();
    let mut attach_events = gdb_attach.subscribe();
    gdb_attach.attach(spinner.id()).await.unwrap();
    let (_att_reason, _) = wait_for_stop(&mut attach_events).await;
    let att_frames = gdb_attach.stack_list_frames(None, None).await.unwrap();
    assert!(
        att_frames.iter().any(|f| f.func == "main"),
        "Expected main in attached stack: {att_frames:?}"
    );
    gdb_attach.detach().await.unwrap();
    gdb_attach.shutdown().await.unwrap();
    let _ = spinner.kill();
    let _ = spinner.wait();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn debugs_gfortran_module_and_allocatable_halo_array() {
    let dir = temp_test_dir("fortran_suite");
    let src = dir.join("fort_sample.f90");
    let bin = dir.join("fort_bin");

    std::fs::write(
        &src,
        r#"module phys_mod
    implicit none
    real(8) :: viscosity = 0.25d0
contains
    subroutine update_cell(field, nx, ny)
        integer, intent(in) :: nx, ny
        real(8), allocatable, intent(inout) :: field(:,:)
        field(2, 3) = field(2, 3) + viscosity * 4.0d0
        print *, 'marker', field(2, 3)
    end subroutine update_cell
end module phys_mod

program fort_test
    use phys_mod
    implicit none
    real(8), allocatable :: field(:,:)
    allocate(field(0:5, -1:4))
    field = 10.0d0
    call update_cell(field, 5, 4)
    deallocate(field)
end program fort_test
"#,
    )
    .unwrap();

    let status = Command::new("gfortran")
        .args([
            "-g",
            "-O0",
            "-fno-omit-frame-pointer",
            "-J",
            dir.to_str().unwrap(),
            src.to_str().unwrap(),
            "-o",
            bin.to_str().unwrap(),
        ])
        .status()
        .expect("invoke gfortran");
    assert!(status.success(), "gfortran compilation failed");

    let gdb = GdbSession::spawn(GdbConfig::default()).await.unwrap();
    let mut events = gdb.subscribe();
    gdb.file_exec_and_symbols(&bin).await.unwrap();

    // Break at `print *, 'marker'` (line 9) right after `field(2, 3)` is updated to 11.0
    gdb.break_insert(&BreakSpec {
        id: 1,
        location: "fort_sample.f90:9".to_string(),
        condition: None,
        temporary: false,
        kind: Default::default(),
    })
    .await
    .unwrap();

    gdb.exec_run().await.unwrap();
    let (reason, _) = wait_for_stop(&mut events).await;
    assert!(matches!(reason, StopReason::BreakpointHit { .. }));

    let frames = gdb.stack_list_frames(None, None).await.unwrap();
    assert!(
        frames[0].func.contains("update_cell"),
        "Unexpected top Fortran frame: {:?}",
        frames[0]
    );

    let vars = gdb.stack_list_variables().await.unwrap();
    let field_var = vars
        .iter()
        .find(|v| v.name == "field")
        .expect("Fortran allocatable dummy 'field' visible");
    assert!(
        field_var.var_type.as_deref().unwrap_or("").contains("real"),
        "Unexpected static Fortran type: {field_var:?}"
    );

    // `-var-create` resolves dynamic allocated DWARF bounds `(0:5,-1:4)` in GDB 8.2+
    let dyn_ftype = gdb.query_dynamic_type("field").await.unwrap();
    assert!(
        dyn_ftype.contains("0:5") && dyn_ftype.contains("-1:4"),
        "Expected non-1 halo bounds (0:5,-1:4) in dynamic Fortran type '{dyn_ftype}'"
    );

    let visc = gdb.evaluate_expression("viscosity").await.unwrap();
    assert!(visc.starts_with("0.25"), "viscosity={visc}");

    let cell = gdb.evaluate_expression("field(2, 3)").await.unwrap();
    assert!(cell.starts_with("11"), "field(2,3)={cell}");

    let inf2 = gdb.add_inferior().await.unwrap();
    assert!(
        inf2.starts_with('i'),
        "Expected inferior ID like i2, got {inf2}"
    );

    gdb.shutdown().await.unwrap();
    let _ = std::fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn contains_unexpected_gdb_crash_without_panicking() {
    let gdb = GdbSession::spawn(GdbConfig::default()).await.unwrap();
    let mut events = gdb.subscribe();
    let pid = gdb.gdb_pid();
    assert!(pid > 0);

    unsafe {
        libc::kill(pid as i32, libc::SIGKILL);
    }

    // Wait briefly for kernel pipe teardown and verify clean ProcessExited error + Exited event
    let saw_exited = timeout(Duration::from_secs(3), async {
        loop {
            if matches!(events.recv().await, Ok(GdbAsyncEvent::Exited)) {
                return true;
            }
        }
    })
    .await
    .unwrap_or(false);
    assert!(
        saw_exited,
        "Expected GdbAsyncEvent::Exited when gdb is SIGKILLed"
    );

    let err = gdb.raw_cmd("-gdb-version").await.unwrap_err();
    assert!(
        matches!(err, GdbError::ProcessExited),
        "Expected ProcessExited, got {err:?}"
    );
}
