//! The protocol between `gripmap-bench` and an external driver (a program that reads
//! observations on its standard input and writes actions to its standard output). Version 1.
//!
//! Text lines end with `\n`; everything binary is little-endian. The driver speaks first.
//!
//! 1. Driver to bench, one line:
//!    `GRIPMAPDRIVER 1 name=NAME window=W grip_known=G`
//!    `NAME` has no spaces. `W` (default 0) asks for the last W sensor readings after the 68
//!    values of the row (13 numbers each, oldest first, as `TASK.md`); `G` (0 or 1, default 0) says that the
//!    row carries the true grip ahead (a driver that is not possible on a real robot, like F).
//! 2. Bench to driver, one line:
//!    `GRIPMAPBENCH 1 obs=N actions=2 robots=R hz=10 window=W grip_known=G`
//!    with `N = 68 + 13 W` the width of one row. The driver checks the numbers and exits at once if
//!    it cannot work with them.
//! 3. Then, per 0.1 s step, bench to driver: `u32 kind` (1 = step, 2 = end), `u32 step` (0, 1, 2, ...).
//!    A step is followed by `f32[R * N]` (robot 0's row first) and `f32[R]` of reset flags (1.0 when the
//!    robot has been replaced since the last step: clear every memory of that robot, else 0.0).
//!    The driver answers with `u32 step` (the same number) and `f32[R * 2]` actions (robot 0 first),
//!    each in [-1, 1]; values outside are clipped, NaN and infinity are an error. After `end`
//!    (kind 2, no payload) the driver exits with status 0.
//!
//! The bench starts a new process for every run (one run is one caution setting on one set of
//! worlds), so a driver needs no reset of its own between runs. It reads the driver's standard error
//! and shows its last lines only if something fails.
//!
//! Failures never block: a driver that exits, does not answer within the timeout, sends the wrong
//! number of bytes, a wrong step number or non-finite actions gives an [`ExecError`] that says
//! which, and the process is killed.

use std::io::{Read, Write};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gripmap_task::{ACTIONS, OBS, WINDOW_FEATURES};

pub const VERSION: u32 = 1;
pub const KIND_STEP: u32 = 1;
pub const KIND_END: u32 = 2;

/// What an external driver asks for in its first line.
#[derive(Clone, Debug, PartialEq)]
pub struct Hello {
    pub name: String,
    pub window: usize,
    pub grip_known: bool,
}

impl Hello {
    pub fn parse(line: &str) -> Result<Hello, String> {
        let mut it = line.split_whitespace();
        if it.next() != Some("GRIPMAPDRIVER") {
            return Err(format!("the first line is not `GRIPMAPDRIVER 1 ...`: {:?}", short(line)));
        }
        match it.next().map(str::parse::<u32>) {
            Some(Ok(VERSION)) => {}
            Some(Ok(v)) => {
                return Err(format!(
                    "the driver speaks protocol version {v}, this bench version {VERSION}"
                ));
            }
            _ => return Err("no protocol version after GRIPMAPDRIVER".into()),
        }
        let mut h = Hello { name: "external".into(), window: 0, grip_known: false };
        for kv in it {
            let (k, v) = kv.split_once('=').ok_or(format!("expected key=value, found {kv:?}"))?;
            match k {
                "name" => h.name = v.to_string(),
                "window" => h.window = v.parse().map_err(|_| format!("window={v}"))?,
                "grip_known" => {
                    h.grip_known = match v {
                        "0" => false,
                        "1" => true,
                        _ => return Err(format!("grip_known={v} (0 or 1)")),
                    }
                }
                _ => return Err(format!("unknown key {k:?} in the driver's first line")),
            }
        }
        if h.window > 200 {
            return Err(format!("window={} is not sensible (at most 200)", h.window));
        }
        Ok(h)
    }

    pub fn line(&self) -> String {
        format!(
            "GRIPMAPDRIVER {VERSION} name={} window={} grip_known={}\n",
            self.name, self.window, self.grip_known as u8
        )
    }

    /// Width of one observation row.
    pub fn width(&self) -> usize {
        OBS + self.window * WINDOW_FEATURES
    }
}

/// The bench's answer to the hello.
pub fn bench_line(hello: &Hello, robots: usize) -> String {
    format!(
        "GRIPMAPBENCH {VERSION} obs={} actions={ACTIONS} robots={robots} hz=10 window={} grip_known={}\n",
        hello.width(),
        hello.window,
        hello.grip_known as u8
    )
}

fn short(s: &str) -> String {
    s.chars().take(80).collect()
}

#[derive(Debug)]
pub enum ExecError {
    Spawn(String),
    /// The driver did not say hello within the time, or what it said is wrong.
    Hello {
        problem: String,
        stderr: String,
    },
    /// The driver ended (end of its output) while the bench waited for `want` bytes.
    Exited {
        step: u32,
        got: usize,
        want: usize,
        status: String,
        stderr: String,
    },
    Timeout {
        step: u32,
        got: usize,
        want: usize,
        secs: f32,
        stderr: String,
    },
    WrongStep {
        step: u32,
        got: u32,
    },
    BadValue {
        step: u32,
        robot: usize,
        value: f32,
    },
    /// More bytes than one answer.
    Extra {
        step: u32,
        extra: usize,
    },
    Write {
        step: u32,
        problem: String,
        stderr: String,
    },
}

impl std::fmt::Display for ExecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let tail = |s: &str| {
            if s.trim().is_empty() {
                "(the driver wrote nothing to its standard error)".to_string()
            } else {
                format!("last lines of its standard error:\n{}", s.trim_end())
            }
        };
        match self {
            ExecError::Spawn(e) => write!(f, "cannot start the external driver: {e}"),
            ExecError::Hello { problem, stderr } => {
                write!(f, "external driver: bad handshake: {problem}; {}", tail(stderr))
            }
            ExecError::Exited { step, got, want, status, stderr } => write!(
                f,
                "external driver ended ({status}) at step {step} after {got} of the {want} bytes of its answer; {}",
                tail(stderr)
            ),
            ExecError::Timeout { step, got, want, secs, stderr } => write!(
                f,
                "external driver did not answer at step {step} within {secs} s (received {got} of the {want} bytes of its answer); killed. {}",
                tail(stderr)
            ),
            ExecError::WrongStep { step, got } => write!(
                f,
                "external driver answered with step number {got} at step {step} (out of step: it sent too much or too little before)"
            ),
            ExecError::BadValue { step, robot, value } => write!(
                f,
                "external driver sent {value} as the action of robot {robot} at step {step} (must be a finite number)"
            ),
            ExecError::Extra { step, extra } => write!(
                f,
                "external driver sent {extra} bytes more than one answer at step {step} (wrong number of values)"
            ),
            ExecError::Write { step, problem, stderr } => write!(
                f,
                "cannot send the observations to the external driver at step {step}: {problem}; {}",
                tail(stderr)
            ),
        }
    }
}

impl std::error::Error for ExecError {}

enum Chunk {
    Data(Vec<u8>),
    Eof,
    Err,
}

/// Times in seconds.
#[derive(Clone, Copy, Debug)]
pub struct Timeouts {
    pub hello: f32,
    pub step: f32,
}

impl Default for Timeouts {
    fn default() -> Self {
        Self { hello: 60.0, step: 30.0 }
    }
}

/// One running external driver.
pub struct ExecSession {
    child: Child,
    tx: Option<Sender<Vec<u8>>>,
    rx: Receiver<Chunk>,
    pending: Vec<u8>,
    write_error: Arc<Mutex<Option<String>>>,
    stderr: Arc<Mutex<Vec<u8>>>,
    timeouts: Timeouts,
    pub hello: Hello,
    robots: usize,
    width: usize,
    step: u32,
    eof: bool,
}

fn spawn(command: &str) -> Result<Child, ExecError> {
    // `exec` replaces the shell, so that killing the child kills the driver and not just a shell.
    Command::new("sh")
        .arg("-c")
        .arg(format!("exec {command}"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| ExecError::Spawn(format!("{command:?}: {e}")))
}

impl ExecSession {
    /// Start `command` and read its first line. The bench's answer is sent by [`ExecSession::start`].
    pub fn open(command: &str, timeouts: Timeouts) -> Result<ExecSession, ExecError> {
        let mut child = spawn(command)?;
        let (mut stdin, mut stdout, mut stderr_pipe) = (
            child.stdin.take().unwrap(),
            child.stdout.take().unwrap(),
            child.stderr.take().unwrap(),
        );
        let stderr = Arc::new(Mutex::new(Vec::new()));
        {
            let keep = stderr.clone();
            std::thread::spawn(move || {
                let mut buf = [0u8; 4096];
                while let Ok(n) = stderr_pipe.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let mut v = keep.lock().unwrap();
                    v.extend_from_slice(&buf[..n]);
                    let len = v.len();
                    if len > 4000 {
                        v.drain(..len - 4000);
                    }
                }
            });
        }
        let (otx, rx) = channel();
        std::thread::spawn(move || {
            let mut buf = vec![0u8; 1 << 16];
            loop {
                match stdout.read(&mut buf) {
                    Ok(0) => {
                        let _ = otx.send(Chunk::Eof);
                        break;
                    }
                    Ok(n) => {
                        if otx.send(Chunk::Data(buf[..n].to_vec())).is_err() {
                            break;
                        }
                    }
                    Err(_) => {
                        let _ = otx.send(Chunk::Err);
                        break;
                    }
                }
            }
        });
        // The writer is a thread, so that a driver that does not read cannot block the bench.
        let (tx, wrx) = channel::<Vec<u8>>();
        let write_error = Arc::new(Mutex::new(None));
        {
            let err = write_error.clone();
            std::thread::spawn(move || {
                for buf in wrx {
                    if let Err(e) = stdin.write_all(&buf).and_then(|_| stdin.flush()) {
                        *err.lock().unwrap() = Some(e.to_string());
                        break;
                    }
                }
                // Dropping `stdin` closes the driver's input.
            });
        }
        let mut s = ExecSession {
            child,
            tx: Some(tx),
            rx,
            pending: Vec::new(),
            write_error,
            stderr,
            timeouts,
            hello: Hello { name: String::new(), window: 0, grip_known: false },
            robots: 0,
            width: OBS,
            step: 0,
            eof: false,
        };
        let line = s.read_line(Duration::from_secs_f32(timeouts.hello))?;
        s.hello = Hello::parse(&line)
            .map_err(|problem| ExecError::Hello { problem, stderr: s.stderr_tail() })?;
        Ok(s)
    }

    /// Only ask what the driver needs, then stop it.
    pub fn probe(command: &str, timeouts: Timeouts) -> Result<Hello, ExecError> {
        Ok(Self::open(command, timeouts)?.hello.clone())
    }

    /// Answer the hello: `robots` rows per step.
    pub fn start(&mut self, robots: usize) -> Result<(), ExecError> {
        self.robots = robots;
        self.width = self.hello.width();
        let line = bench_line(&self.hello, robots);
        self.send(line.into_bytes())
            .map_err(|problem| ExecError::Hello { problem, stderr: self.stderr_tail() })
    }

    fn stderr_tail(&self) -> String {
        std::thread::sleep(Duration::from_millis(20));
        let v = self.stderr.lock().unwrap();
        let text = String::from_utf8_lossy(&v).to_string();
        let lines: Vec<&str> = text.lines().collect();
        lines[lines.len().saturating_sub(12)..].join("\n")
    }

    fn send(&mut self, buf: Vec<u8>) -> Result<(), String> {
        if let Some(e) = self.write_error.lock().unwrap().clone() {
            return Err(e);
        }
        match &self.tx {
            Some(tx) => tx.send(buf).map_err(|_| "the writer stopped".to_string()),
            None => Err("closed".into()),
        }
    }

    fn status(&mut self) -> String {
        for _ in 0..20 {
            if let Ok(Some(st)) = self.child.try_wait() {
                return format!("{st}");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        "output closed, still running".to_string()
    }

    /// Wait until `want` bytes are pending (or the deadline passes). On failure: (got, how).
    fn fill(&mut self, want: usize, deadline: Instant) -> Result<(), (usize, bool)> {
        while self.pending.len() < want {
            if self.eof {
                return Err((self.pending.len(), true));
            }
            let left = deadline.saturating_duration_since(Instant::now());
            match self.rx.recv_timeout(left) {
                Ok(Chunk::Data(d)) => self.pending.extend(d),
                Ok(Chunk::Eof) | Ok(Chunk::Err) | Err(RecvTimeoutError::Disconnected) => {
                    self.eof = true;
                }
                Err(RecvTimeoutError::Timeout) => return Err((self.pending.len(), false)),
            }
        }
        Ok(())
    }

    fn read_line(&mut self, limit: Duration) -> Result<String, ExecError> {
        let deadline = Instant::now() + limit;
        loop {
            if let Some(p) = self.pending.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = self.pending.drain(..=p).collect();
                return Ok(String::from_utf8_lossy(&line).trim().to_string());
            }
            if self.pending.len() > 4096 {
                return Err(ExecError::Hello {
                    problem: "no end of line in the first 4096 bytes".into(),
                    stderr: self.stderr_tail(),
                });
            }
            let want = self.pending.len() + 1;
            if let Err((got, ended)) = self.fill(want, deadline) {
                let problem = if ended {
                    format!("the driver ended ({}) before it said hello", self.status())
                } else {
                    format!("no hello line within {} s ({got} bytes received)", limit.as_secs_f32())
                };
                return Err(ExecError::Hello { problem, stderr: self.stderr_tail() });
            }
        }
    }

    /// One step: `obs` is `robots * width` values, `fresh` one flag per robot. Writes the
    /// actions (clipped to [-1, 1]).
    pub fn step(
        &mut self,
        obs: &[f32],
        fresh: &[bool],
        actions: &mut [f32],
    ) -> Result<(), ExecError> {
        let step = self.step;
        assert_eq!(obs.len(), self.robots * self.width, "observation size");
        assert_eq!(fresh.len(), self.robots);
        assert_eq!(actions.len(), self.robots * ACTIONS);
        let mut buf = Vec::with_capacity(8 + 4 * (obs.len() + fresh.len()));
        buf.extend_from_slice(&KIND_STEP.to_le_bytes());
        buf.extend_from_slice(&step.to_le_bytes());
        for x in obs {
            buf.extend_from_slice(&x.to_le_bytes());
        }
        for &f in fresh {
            buf.extend_from_slice(&(f as u8 as f32).to_le_bytes());
        }
        if let Err(problem) = self.send(buf) {
            let stderr = self.stderr_tail();
            return Err(ExecError::Write { step, problem, stderr });
        }
        let want = 4 + 4 * actions.len();
        let deadline = Instant::now() + Duration::from_secs_f32(self.timeouts.step);
        if let Err((got, ended)) = self.fill(want, deadline) {
            let stderr = self.stderr_tail();
            return Err(if ended {
                ExecError::Exited { step, got, want, status: self.status(), stderr }
            } else {
                ExecError::Timeout { step, got, want, secs: self.timeouts.step, stderr }
            });
        }
        let reply: Vec<u8> = self.pending.drain(..want).collect();
        let got_step = u32::from_le_bytes(reply[..4].try_into().unwrap());
        if got_step != step {
            return Err(ExecError::WrongStep { step, got: got_step });
        }
        if !self.pending.is_empty() {
            return Err(ExecError::Extra { step, extra: self.pending.len() });
        }
        for (k, c) in reply[4..].as_chunks::<4>().0.iter().enumerate() {
            let v = f32::from_le_bytes(*c);
            if !v.is_finite() {
                return Err(ExecError::BadValue { step, robot: k / ACTIONS, value: v });
            }
            actions[k] = v.clamp(-1.0, 1.0);
        }
        self.step += 1;
        Ok(())
    }

    /// Tell the driver to end and wait a little for it; kills it if it does not.
    pub fn finish(mut self) {
        let mut buf = KIND_END.to_le_bytes().to_vec();
        buf.extend_from_slice(&self.step.to_le_bytes());
        let _ = self.send(buf);
        self.tx = None;
        for _ in 0..100 {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        // Drop kills it.
    }
}

impl Drop for ExecSession {
    fn drop(&mut self) {
        if let Ok(None) = self.child.try_wait() {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
    }
}

// --- the driver side, in Rust: `gripmap-bench serve` and the self-test drivers ---------------------

/// Read exactly `buf.len()` bytes; `Ok(false)` at a clean end of input before the first byte.
fn read_full(r: &mut impl Read, buf: &mut [u8]) -> std::io::Result<bool> {
    let mut at = 0;
    while at < buf.len() {
        let n = r.read(&mut buf[at..])?;
        if n == 0 {
            if at == 0 {
                return Ok(false);
            }
            return Err(std::io::ErrorKind::UnexpectedEof.into());
        }
        at += n;
    }
    Ok(true)
}

/// What a driver written in Rust implements to be served through the protocol: it is the
/// observation rows only, so no map and nothing from the environment.
pub trait RowDriver {
    /// Rows of `width` values, one reset flag per robot, `robots * ACTIONS` actions out.
    fn act(&mut self, rows: &[f32], width: usize, fresh: &[bool], out: &mut [f32]);
}

/// Speak the driver side on `input` and `output` (a host for `RowDriver`s).
pub fn serve(
    hello: &Hello,
    driver: &mut dyn RowDriver,
    input: &mut impl Read,
    output: &mut impl Write,
) -> Result<(), String> {
    output
        .write_all(hello.line().as_bytes())
        .and_then(|_| output.flush())
        .map_err(|e| e.to_string())?;
    let mut line = Vec::new();
    let mut b = [0u8; 1];
    loop {
        if !read_full(input, &mut b).map_err(|e| e.to_string())? {
            return Ok(());
        }
        if b[0] == b'\n' {
            break;
        }
        line.push(b[0]);
    }
    let text = String::from_utf8_lossy(&line).to_string();
    let field = |k: &str| {
        text.split_whitespace()
            .find_map(|t| t.strip_prefix(&format!("{k}=")))
            .and_then(|v| v.parse::<usize>().ok())
    };
    let (Some(width), Some(robots)) = (field("obs"), field("robots")) else {
        return Err(format!("bad line from the bench: {text}"));
    };
    if width != hello.width() {
        return Err(format!("the bench says obs={width}, this driver needs {}", hello.width()));
    }
    let mut obs = vec![0f32; robots * width];
    let mut fresh_f = vec![0f32; robots];
    let mut out = vec![0f32; robots * ACTIONS];
    let mut bytes = vec![0u8; 4 * (robots * width + robots)];
    loop {
        let mut h = [0u8; 8];
        if !read_full(input, &mut h).map_err(|e| e.to_string())? {
            return Ok(());
        }
        let kind = u32::from_le_bytes(h[..4].try_into().unwrap());
        let step = u32::from_le_bytes(h[4..].try_into().unwrap());
        if kind == KIND_END {
            return Ok(());
        }
        if kind != KIND_STEP {
            return Err(format!("unknown frame kind {kind}"));
        }
        input.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        for (x, c) in obs.iter_mut().chain(fresh_f.iter_mut()).zip(bytes.as_chunks::<4>().0.iter())
        {
            *x = f32::from_le_bytes(*c);
        }
        let fresh: Vec<bool> = fresh_f.iter().map(|&f| f > 0.5).collect();
        driver.act(&obs, width, &fresh, &mut out);
        let mut reply = Vec::with_capacity(4 + 4 * out.len());
        reply.extend_from_slice(&step.to_le_bytes());
        for x in &out {
            reply.extend_from_slice(&x.to_le_bytes());
        }
        output.write_all(&reply).and_then(|_| output.flush()).map_err(|e| e.to_string())?;
    }
}

/// Drivers that misbehave in one defined way, for the tests of the failure cases
/// (`gripmap-bench selftest-driver MODE`).
pub struct Misbehave {
    pub mode: String,
}

impl RowDriver for Misbehave {
    fn act(&mut self, rows: &[f32], width: usize, _fresh: &[bool], out: &mut [f32]) {
        let _ = (rows, width);
        match self.mode.as_str() {
            "good" => out.fill(0.2),
            "nan" => out.fill(f32::NAN),
            "loud" => {
                out.fill(0.0);
                eprintln!("selftest driver: about to fail on purpose");
            }
            _ => out.fill(0.0),
        }
    }
}
