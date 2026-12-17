//! The failure cases of the external-driver protocol: a driver that exits, hangs, answers with
//! the wrong size, wrong step, NaN, says nothing or does not read must give a clear error
//! within the timeout and never block.

use gripmap_bench::protocol::{ExecError, ExecSession, Timeouts};
use std::time::{Duration, Instant};

const BIN: &str = env!("CARGO_BIN_EXE_gripmap-bench");

fn cmd(mode: &str) -> String {
    format!("{BIN} selftest-driver {mode}")
}

fn t(hello: f32, step: f32) -> Timeouts {
    Timeouts { hello, step }
}

/// Run `steps` steps against a self-test driver with `robots` robots; the first error.
fn drive(mode: &str, robots: usize, steps: usize, timeouts: Timeouts) -> Result<(), ExecError> {
    let mut s = ExecSession::open(&cmd(mode), timeouts)?;
    s.start(robots)?;
    let obs = vec![0.25f32; robots * 68];
    let fresh = vec![false; robots];
    let mut act = vec![0.0f32; robots * 2];
    for _ in 0..steps {
        s.step(&obs, &fresh, &mut act)?;
    }
    s.finish();
    Ok(())
}

#[test]
fn a_good_driver_works() {
    let mut s = ExecSession::open(&cmd("good"), t(10.0, 10.0)).unwrap();
    assert_eq!(s.hello.name, "selftest_good");
    s.start(3).unwrap();
    let mut act = vec![0.0f32; 6];
    for _ in 0..5 {
        s.step(&vec![0.0; 3 * 68], &[false, true, false], &mut act).unwrap();
        assert!(act.iter().all(|a| (*a - 0.1).abs() < 1e-6));
    }
    s.finish();
}

#[test]
fn exits_in_the_middle() {
    let e = drive("exit", 4, 10, t(10.0, 10.0)).unwrap_err();
    let text = e.to_string();
    assert!(matches!(e, ExecError::Exited { step: 2, .. } | ExecError::Write { .. }), "{text}");
    assert!(text.contains("crashing at step 2"), "the driver's own message is shown: {text}");
}

#[test]
fn hangs_gives_a_timeout() {
    let t0 = Instant::now();
    let e = drive("hang", 4, 10, t(10.0, 1.5)).unwrap_err();
    assert!(matches!(e, ExecError::Timeout { step: 2, .. }), "{e}");
    assert!(t0.elapsed() < Duration::from_secs(8), "must not wait much longer than the timeout");
    assert!(e.to_string().contains("did not answer at step 2"));
}

#[test]
fn too_few_values() {
    let e = drive("short", 4, 10, t(10.0, 1.0)).unwrap_err();
    match e {
        ExecError::Timeout { step: 2, got, want, .. } => assert!(got < want),
        e => panic!("{e}"),
    }
}

#[test]
fn too_many_values() {
    let e = drive("long", 4, 10, t(10.0, 5.0)).unwrap_err();
    assert!(matches!(e, ExecError::Extra { step: 2, .. } | ExecError::WrongStep { .. }), "{e}");
}

#[test]
fn wrong_step_number() {
    let e = drive("wrongstep", 4, 10, t(10.0, 5.0)).unwrap_err();
    assert!(matches!(e, ExecError::WrongStep { step: 2, got: 7 }), "{e}");
}

#[test]
fn not_a_number() {
    let e = drive("nan", 4, 10, t(10.0, 5.0)).unwrap_err();
    assert!(matches!(e, ExecError::BadValue { step: 2, robot: 0, .. }), "{e}");
}

#[test]
fn silent_driver_gives_a_hello_timeout() {
    let t0 = Instant::now();
    let e = ExecSession::open(&cmd("silent"), t(1.0, 1.0)).err().unwrap();
    assert!(matches!(e, ExecError::Hello { .. }), "{e}");
    assert!(e.to_string().contains("no hello line within"));
    assert!(t0.elapsed() < Duration::from_secs(6));
}

#[test]
fn exit_before_hello() {
    let e = ExecSession::open(&cmd("exit_at_start"), t(10.0, 1.0)).err().unwrap();
    let text = e.to_string();
    assert!(matches!(e, ExecError::Hello { .. }), "{text}");
    assert!(
        text.contains("before it said hello") && text.contains("exiting before hello"),
        "{text}"
    );
}

#[test]
fn garbage_first_line() {
    let e = ExecSession::open(&cmd("garbage"), t(10.0, 1.0)).err().unwrap();
    assert!(e.to_string().contains("not `GRIPMAPDRIVER 1"), "{e}");
}

#[test]
fn missing_program() {
    let e = ExecSession::open("/nonexistent/driver --x", t(5.0, 1.0)).err().unwrap();
    assert!(matches!(e, ExecError::Hello { .. } | ExecError::Spawn(_)), "{e}");
}

#[test]
fn a_driver_that_does_not_read_cannot_block_the_bench() {
    // 700 robots: 190 kB per step, more than a pipe holds.
    let t0 = Instant::now();
    let e = drive("noread", 700, 5, t(10.0, 1.5)).unwrap_err();
    assert!(matches!(e, ExecError::Timeout { step: 0, .. }), "{e}");
    assert!(t0.elapsed() < Duration::from_secs(8));
}

/// The Python example of the documents really works: it starts, answers and goes slower with
/// more caution.
#[test]
fn the_python_example_drives() {
    let script = format!("{}/../../examples/bench/driver.py", env!("CARGO_MANIFEST_DIR"));
    let mut s = ExecSession::open(&format!("python3 '{script}'"), t(30.0, 30.0)).unwrap();
    assert_eq!(s.hello.name, "python_example");
    s.start(2).unwrap();
    // two robots on a straight route far from the goal: bold (caution 0) and careful (caution 1)
    let mut obs = vec![0.0f32; 2 * 68];
    for (i, c) in [(0, -1.0), (1, 1.0)] {
        obs[i * 68 + 36] = 1.0;
        obs[i * 68 + 37] = 1.0;
        obs[i * 68 + 53] = c;
    }
    let mut act = vec![0.0f32; 4];
    s.step(&obs, &[false, false], &mut act).unwrap();
    assert!(act[0] > 0.9 && act[2] < 0.0 && act[2] > -1.0, "{act:?}");
    s.finish();
}
