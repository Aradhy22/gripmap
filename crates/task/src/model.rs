//! Policies and sensors of phase 4 that are more than the plain MLP of `policy.rs`, and the
//! drivers that run them. Plain Rust, no learning library.
//!
//! The file format of `policy.rs` (version 1) is unchanged and still loads. Version 2 adds a
//! `"kind"` to the one-line JSON header:
//!
//! * `"kind":"mlp"`, `"output":"linear"`: the same body as version 1, but the output layer is
//!   not squashed with tanh (used for sensors). Without `"output"` it is tanh.
//! * `"kind":"gru"`: a GRU over the normalised input, then dense layers on the input and the
//!   state together. Header keys as version 1 plus `"gru":H` (state size) and `"output"`
//!   (`"tanh"` for a driver, `"linear"` for a sensor). Body (little-endian `f32`): if
//!   `normalise`, `obs` means and `obs` standard deviations; then the GRU: `Wx` (3H x obs, rows
//!   in the order reset, update, new), `bx` (3H), `Wh` (3H x H), `bh` (3H); then the dense
//!   layers, whose first layer has `obs + H` inputs, the concatenation `[x_norm, h]`, each
//!   as weights row by row and biases. The GRU is
//!   `r = s(Wir x + bir + Whr h + bhr)`, `z = s(Wiz x + biz + Whz h + bhz)`,
//!   `n = tanh(Win x + bin + r (Whn h + bhn))`, `h' = (1 - z) n + z h`, with `s` the logistic
//!   function. The state starts at zero and is cleared when a robot is replaced
//!   (`TaskEnv::fresh`), not at the end of a trip.
//! * `"kind":"sensed"`: a driver with a grip sensor in front: header keys `"sensor_bytes"`,
//!   `"actor_bytes"`, `"kappa"` and `"prior"` (see [`Fusion`]); the body is the sensor file and
//!   then the actor file (a version 1 MLP with `OBS + SENSOR_FEATURES` inputs), each complete.
//!
//! The grip sensor (a `gru` file or a linear `mlp` file on `OBS + window * 13` inputs, see
//! `Extra::window`) gives seven numbers per step: mean and log variance of the logarithm of the
//! floor grip under the robot for soft rubber, and of the logarithm of the robot's own tyre
//! factor on dry and on wet floor, and the logit of the probability of slick floor
//! ([`SENSOR_OUT`]).

use crate::announce::{ANNOUNCE_FEATURES, AnnounceConfig, Announcer};
use crate::env::{ACTIONS, Driver, Extra, OBS, TaskEnv, WINDOW_FEATURES};
use crate::policy::{Activation, Layer, Policy, PolicyDriver, PolicyError, bad, field, run_layers};
use crate::shared_map::{
    HIND_IN, Hindsight, MAP_FEATURES, MapConfig, SharedMaps, header_fields, parse_header,
};

/// Numbers a sensor gives: (mean, log variance) of ln grip, ln tyre factor dry, ln tyre factor
/// wet, and the logit of the probability that the floor under the robot is slick (soft rubber
/// grip below 0.3).
pub const SENSOR_OUT: usize = 7;
/// Numbers the driver gets from the sensor, see [`SensedPolicy::features`].
pub const SENSOR_FEATURES: usize = 7;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// A GRU followed by dense layers (see the module docs).
#[derive(Clone, Debug, PartialEq)]
pub struct GruPolicy {
    pub obs: usize,
    pub hid: usize,
    pub normalise: bool,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub wx: Vec<f32>,
    pub bx: Vec<f32>,
    pub wh: Vec<f32>,
    pub bh: Vec<f32>,
    pub activation: Activation,
    /// Dense layers; the first takes `obs + hid` inputs.
    pub layers: Vec<Layer>,
    /// Tanh on the output (drivers) or linear (sensors).
    pub squash: bool,
}

/// Scratch buffers for one robot's step.
#[derive(Default)]
pub struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
    gi: Vec<f32>,
    gh: Vec<f32>,
}

impl GruPolicy {
    pub fn actions(&self) -> usize {
        self.layers.last().map_or(0, |l| l.outputs)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        let Some(nl) = bytes.iter().position(|&b| b == b'\n') else { return bad("no header line") };
        let Ok(header) = std::str::from_utf8(&bytes[..nl]) else {
            return bad("header is not text");
        };
        if field(header, "format") != Some("\"fleet_rl_policy\"")
            || field(header, "version") != Some("2")
            || field(header, "kind") != Some("\"gru\"")
        {
            return bad("not a version 2 gru file");
        }
        let num = |k: &str| field(header, k).and_then(|s| s.parse::<usize>().ok());
        let (Some(obs), Some(hid), Some(actions)) = (num("obs"), num("gru"), num("actions")) else {
            return bad("obs, gru or actions");
        };
        let normalise = match field(header, "normalise") {
            Some("true") => true,
            Some("false") => false,
            _ => return bad("normalise"),
        };
        let squash = match field(header, "output") {
            Some("\"tanh\"") | None => true,
            Some("\"linear\"") => false,
            _ => return bad("output"),
        };
        if field(header, "activation") != Some("\"tanh\"") {
            return bad("activation must be tanh");
        }
        let Some(list) = field(header, "layers") else { return bad("layers") };
        let hidden: Vec<usize> = list
            .trim_matches(['[', ']'])
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse())
            .collect::<Result<_, _>>()
            .or_else(|_| bad("layers"))?;
        let mut sizes = vec![obs + hid];
        sizes.extend(&hidden);
        sizes.push(actions);
        let mut want = 3 * hid * (obs + hid + 2);
        if normalise {
            want += 2 * obs;
        }
        for w in sizes.windows(2) {
            want += w[0] * w[1] + w[1];
        }
        let body = &bytes[nl + 1..];
        if body.len() != 4 * want {
            return bad(&format!("expected {} weights, found {} bytes", want, body.len()));
        }
        let mut floats = body.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c));
        let mut take = |n: usize| -> Vec<f32> { floats.by_ref().take(n).collect() };
        let (mean, std) =
            if normalise { (take(obs), take(obs)) } else { (vec![0.0; obs], vec![1.0; obs]) };
        let (wx, bx, wh, bh) =
            (take(3 * hid * obs), take(3 * hid), take(3 * hid * hid), take(3 * hid));
        let layers = sizes
            .windows(2)
            .map(|w| Layer {
                inputs: w[0],
                outputs: w[1],
                weights: take(w[0] * w[1]),
                bias: take(w[1]),
            })
            .collect();
        Ok(Self {
            obs,
            hid,
            normalise,
            mean,
            std,
            wx,
            bx,
            wh,
            bh,
            activation: Activation::Tanh,
            layers,
            squash,
        })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let hidden: Vec<String> =
            self.layers[..self.layers.len() - 1].iter().map(|l| l.outputs.to_string()).collect();
        let header = format!(
            "{{\"format\":\"fleet_rl_policy\",\"version\":2,\"kind\":\"gru\",\"obs\":{},\"gru\":{},\"layers\":[{}],\"activation\":\"tanh\",\"actions\":{},\"normalise\":{},\"output\":\"{}\"}}\n",
            self.obs,
            self.hid,
            hidden.join(","),
            self.actions(),
            self.normalise,
            if self.squash { "tanh" } else { "linear" }
        );
        let mut out = header.into_bytes();
        let mut put = |v: &[f32]| {
            for x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
        };
        if self.normalise {
            put(&self.mean);
            put(&self.std);
        }
        for v in [&self.wx, &self.bx, &self.wh, &self.bh] {
            put(v);
        }
        for l in &self.layers {
            put(&l.weights);
            put(&l.bias);
        }
        out
    }

    /// One step: update the state `h` (`hid` numbers) with the observation and write the
    /// output (`actions()` numbers).
    pub fn step(&self, h: &mut [f32], obs: &[f32], out: &mut [f32], sc: &mut Scratch) {
        let (hd, h3) = (self.hid, 3 * self.hid);
        let Scratch { a, b, gi, gh } = sc;
        a.clear();
        a.extend(
            obs.iter().zip(self.mean.iter().zip(&self.std)).map(|(x, (m, s))| {
                if self.normalise { ((x - m) / s).clamp(-10.0, 10.0) } else { *x }
            }),
        );
        gi.clear();
        gi.extend_from_slice(&self.bx);
        gh.clear();
        gh.extend_from_slice(&self.bh);
        for o in 0..h3 {
            let row = &self.wx[o * self.obs..(o + 1) * self.obs];
            let mut s = 0.0;
            for (w, x) in row.iter().zip(a.iter()) {
                s += w * x;
            }
            gi[o] += s;
            let row = &self.wh[o * hd..(o + 1) * hd];
            let mut s = 0.0;
            for (w, x) in row.iter().zip(h.iter()) {
                s += w * x;
            }
            gh[o] += s;
        }
        for j in 0..hd {
            let r = sigmoid(gi[j] + gh[j]);
            let z = sigmoid(gi[hd + j] + gh[hd + j]);
            let n = (gi[2 * hd + j] + r * gh[2 * hd + j]).tanh();
            h[j] = (1.0 - z) * n + z * h[j];
        }
        a.extend_from_slice(h);
        run_layers(&self.layers, self.activation, self.squash, a, b);
        out.copy_from_slice(&a[..out.len()]);
    }
}

/// How the per-step estimates of the robot's own tyre factor are combined over time. With
/// `kappa == 0` nothing is combined (the sensor's own numbers are used, as for a GRU that
/// carries the history itself). Otherwise each step adds the information `kappa / variance`
/// to a running estimate of ln(tyre factor) that starts at the prior (mean and standard
/// deviation for dry, then for wet floor): `kappa` is below one because the errors of
/// successive steps are not independent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fusion {
    pub kappa: f32,
    pub prior: [f32; 4],
}

/// The grip sensor: a linear MLP over `OBS + window * 13` numbers, or a GRU over the base
/// observation.
#[derive(Clone, Debug, PartialEq)]
pub enum SensorNet {
    Window(Policy),
    Gru(GruPolicy),
}

impl SensorNet {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        match Model::from_bytes(bytes)? {
            Model::Mlp { policy, squash: false } => Ok(SensorNet::Window(policy)),
            Model::Gru(g) if !g.squash => Ok(SensorNet::Gru(g)),
            _ => bad("not a sensor file (needs a linear output)"),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            SensorNet::Window(p) => linear_mlp_bytes(p),
            SensorNet::Gru(g) => g.to_bytes(),
        }
    }

    /// Length of the window of readings it needs in the observation (0 if none).
    pub fn window(&self) -> usize {
        match self {
            SensorNet::Window(p) => (p.obs - OBS) / WINDOW_FEATURES,
            SensorNet::Gru(g) => (g.obs - OBS) / WINDOW_FEATURES,
        }
    }

    pub fn hid(&self) -> usize {
        match self {
            SensorNet::Window(_) => 0,
            SensorNet::Gru(g) => g.hid,
        }
    }

    /// The six numbers for one observation row (`state` has `hid()` numbers, ignored by the
    /// window sensor). Clears nothing: call `state.fill(0.0)` when the robot is replaced.
    pub fn raw(&self, state: &mut [f32], row: &[f32], sc: &mut Scratch) -> [f32; SENSOR_OUT] {
        let mut out = [0.0f32; SENSOR_OUT];
        match self {
            SensorNet::Window(p) => {
                let mut two = [std::mem::take(&mut sc.a), std::mem::take(&mut sc.b)];
                p.act_with(row, &mut out, &mut two, false);
                [sc.a, sc.b] = two;
            }
            SensorNet::Gru(g) => g.step(state, &row[..g.obs], &mut out, sc),
        }
        out
    }
}

/// What a robot's sensor remembers: the GRU state and the fused tyre estimates
/// (information and information times mean, for dry and for wet floor).
#[derive(Clone, Debug, Default)]
pub struct RobotSense {
    /// State of the actor, if it is recurrent.
    pub ha: Vec<f32>,
    pub h: Vec<f32>,
    pub fuse: [f32; 4],
    /// The features given to the actor at the last step (for labels and statistics).
    pub last: [f32; SENSOR_FEATURES],
}

/// A driver with a grip sensor: the actor sees the base observation and
/// [`SENSOR_FEATURES`] numbers made by the sensor.
#[derive(Clone, Debug, PartialEq)]
pub struct SensedPolicy {
    pub sensor: SensorNet,
    pub fusion: Fusion,
    /// The actor on the base observation and the sensor features (an MLP)...
    pub actor: Policy,
    /// ... or, if given, a GRU actor instead (then `actor` is a placeholder).
    pub rec: Option<GruPolicy>,
}

impl SensedPolicy {
    pub fn new_state(&self) -> RobotSense {
        let mut s = RobotSense {
            ha: vec![0.0; self.rec.as_ref().map_or(0, |g| g.hid)],
            h: vec![0.0; self.sensor.hid()],
            fuse: [0.0; 4],
            last: [0.0; SENSOR_FEATURES],
        };
        self.clear(&mut s);
        s
    }

    /// A replaced robot has no memory.
    pub fn clear(&self, s: &mut RobotSense) {
        s.h.fill(0.0);
        s.ha.fill(0.0);
        s.last = [0.0; SENSOR_FEATURES];
        let p = self.fusion.prior;
        for k in 0..2 {
            let info = 1.0 / (p[2 * k + 1] * p[2 * k + 1]);
            s.fuse[2 * k] = info;
            s.fuse[2 * k + 1] = info * p[2 * k];
        }
    }

    /// Update the memory with one observation row and return what the actor gets:
    /// mean ln grip, its certainty (minus the log of its standard deviation), the mean of
    /// ln tyre factor dry and wet, and their certainties.
    pub fn features(
        &self,
        s: &mut RobotSense,
        row: &[f32],
        sc: &mut Scratch,
    ) -> [f32; SENSOR_FEATURES] {
        let r = self.sensor.raw(&mut s.h, row, sc);
        let lv = |i: usize| r[i].clamp(-9.0, 3.0);
        let mut f = [r[0], -0.5 * lv(1), 0.0, 0.0, 0.0, 0.0, r[6]];
        for k in 0..2 {
            let (mu, v) = (r[2 + 2 * k], lv(3 + 2 * k));
            if self.fusion.kappa > 0.0 {
                let w = self.fusion.kappa * (-v).exp();
                s.fuse[2 * k] += w;
                s.fuse[2 * k + 1] += w * mu;
                f[2 + k] = s.fuse[2 * k + 1] / s.fuse[2 * k];
                f[4 + k] = 0.5 * s.fuse[2 * k].ln();
            } else {
                f[2 + k] = mu;
                f[4 + k] = -0.5 * v;
            }
        }
        f
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let (sb, ab) = (
            self.sensor.to_bytes(),
            self.rec.as_ref().map_or_else(|| self.actor.to_bytes(), |g| g.to_bytes()),
        );
        let p = self.fusion.prior;
        let mut out = format!(
            "{{\"format\":\"fleet_rl_policy\",\"version\":2,\"kind\":\"sensed\",\"sensor_bytes\":{},\"actor_bytes\":{},\"actor_kind\":\"{}\",\"kappa\":{:?},\"prior\":[{:?},{:?},{:?},{:?}]}}\n",
            sb.len(),
            ab.len(),
            if self.rec.is_some() { "gru" } else { "mlp" },
            self.fusion.kappa,
            p[0],
            p[1],
            p[2],
            p[3]
        )
        .into_bytes();
        out.extend(sb);
        out.extend(ab);
        out
    }
}

impl SensedPolicy {
    /// Parse a file of kind `sensed`; the actor takes `extra_inputs` more inputs than
    /// `OBS + SENSOR_FEATURES` (the map values of driver E).
    pub fn from_bytes(bytes: &[u8], extra_inputs: usize) -> Result<Self, PolicyError> {
        let Some(nl) = bytes.iter().position(|&b| b == b'\n') else { return bad("no header line") };
        let Ok(header) = std::str::from_utf8(&bytes[..nl]) else {
            return bad("header is not text");
        };
        let num = |k: &str| field(header, k).and_then(|s| s.parse::<usize>().ok());
        let (Some(sb), Some(ab)) = (num("sensor_bytes"), num("actor_bytes")) else {
            return bad("sensor_bytes or actor_bytes");
        };
        let Some(kappa) = field(header, "kappa").and_then(|s| s.parse::<f32>().ok()) else {
            return bad("kappa");
        };
        let Some(list) = field(header, "prior") else { return bad("prior") };
        let p: Vec<f32> = list
            .trim_matches(['[', ']'])
            .split(',')
            .map(|s| s.trim().parse())
            .collect::<Result<_, _>>()
            .or_else(|_| bad("prior"))?;
        if p.len() != 4 || bytes.len() != nl + 1 + sb + ab {
            return bad("sensed file has the wrong size");
        }
        let body = &bytes[nl + 1..];
        let sensor = SensorNet::from_bytes(&body[..sb])?;
        let (actor, rec) = if field(header, "actor_kind") == Some("\"gru\"") {
            let g = GruPolicy::from_bytes(&body[sb..])?;
            let placeholder = Policy {
                obs: g.obs,
                activation: Activation::Tanh,
                mean: vec![],
                std: vec![],
                normalise: false,
                layers: vec![],
            };
            (placeholder, Some(g))
        } else {
            (Policy::from_bytes(&body[sb..])?, None)
        };
        if actor.obs != OBS + SENSOR_FEATURES + extra_inputs {
            return bad("the actor has the wrong number of inputs");
        }
        Ok(SensedPolicy {
            sensor,
            fusion: Fusion { kappa, prior: [p[0], p[1], p[2], p[3]] },
            actor,
            rec,
        })
    }
}

fn linear_mlp_bytes(p: &Policy) -> Vec<u8> {
    let bytes = p.to_bytes();
    let nl = bytes.iter().position(|&b| b == b'\n').unwrap();
    let header = std::str::from_utf8(&bytes[..nl])
        .unwrap()
        .replace("\"version\":1,", "\"version\":2,\"kind\":\"mlp\",")
        .replace('}', ",\"output\":\"linear\"}");
    let mut out = header.into_bytes();
    out.push(b'\n');
    out.extend_from_slice(&bytes[nl + 1..]);
    out
}

/// Any exported model.
#[derive(Clone, Debug, PartialEq)]
#[allow(clippy::large_enum_variant)]
pub enum Model {
    /// A version 1 policy (`squash`), or a version 2 mlp with a linear output.
    Mlp {
        policy: Policy,
        squash: bool,
    },
    Gru(GruPolicy),
    Sensed(SensedPolicy),
    Mapped(MappedPolicy),
}

impl Model {
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self, PolicyError> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        let Some(nl) = bytes.iter().position(|&b| b == b'\n') else { return bad("no header line") };
        let Ok(header) = std::str::from_utf8(&bytes[..nl]) else {
            return bad("header is not text");
        };
        match (field(header, "version"), field(header, "kind")) {
            (Some("1"), _) => Ok(Model::Mlp { policy: Policy::from_bytes(bytes)?, squash: true }),
            (Some("2"), Some("\"mlp\"")) => {
                let squash = match field(header, "output") {
                    Some("\"linear\"") => false,
                    Some("\"tanh\"") | None => true,
                    _ => return bad("output"),
                };
                Ok(Model::Mlp { policy: Policy::parse(bytes, true)?, squash })
            }
            (Some("2"), Some("\"gru\"")) => Ok(Model::Gru(GruPolicy::from_bytes(bytes)?)),
            (Some("2"), Some("\"sensed\"")) => {
                Ok(Model::Sensed(SensedPolicy::from_bytes(bytes, 0)?))
            }
            (Some("2"), Some("\"mapped\"")) => Ok(Model::Mapped(MappedPolicy::from_bytes(bytes)?)),
            _ => bad("unsupported version or kind"),
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            Model::Mlp { policy, squash: true } => policy.to_bytes(),
            Model::Mlp { policy, squash: false } => linear_mlp_bytes(policy),
            Model::Gru(g) => g.to_bytes(),
            Model::Sensed(s) => s.to_bytes(),
            Model::Mapped(m) => m.to_bytes(),
        }
    }

    /// Length of the window of readings the model needs in the observation.
    pub fn window(&self) -> usize {
        match self {
            Model::Mlp { policy, .. } if policy.obs > OBS => 0, // the caller says (`:win`)
            Model::Sensed(s) => s.sensor.window(),
            Model::Mapped(m) => m.sensed.sensor.window(),
            _ => 0,
        }
    }

    pub fn driver(&self, threads: usize) -> Box<dyn Driver> {
        match self {
            Model::Mlp { policy, squash: true } => {
                Box::new(PolicyDriver::new(policy.clone(), threads))
            }
            Model::Mlp { .. } => panic!("a sensor with a linear output cannot drive"),
            Model::Gru(g) => {
                assert!(g.squash, "a sensor cannot drive");
                Box::new(RecurrentDriver { policy: g.clone(), states: Vec::new(), threads })
            }
            Model::Sensed(s) => {
                Box::new(SensedDriver { policy: s.clone(), states: Vec::new(), threads })
            }
            Model::Mapped(m) => Box::new(MappedDriver::new(m.clone(), threads)),
        }
    }
}

fn run_parallel<S: Send>(
    threads: usize,
    rows: usize,
    states: &mut [S],
    actions: &mut [f32],
    work: impl Fn(usize, &mut [S], &mut [f32]) + Sync,
) {
    let threads = threads.clamp(1, rows.max(1));
    if threads == 1 {
        work(0, states, actions);
        return;
    }
    let per = rows.div_ceil(threads);
    std::thread::scope(|sc| {
        for (c, (st, out)) in
            states.chunks_mut(per).zip(actions.chunks_mut(per * ACTIONS)).enumerate()
        {
            let work = &work;
            sc.spawn(move || work(c * per, st, out));
        }
    });
}

/// Drives with a GRU policy; the memory of a robot is cleared when it is replaced.
pub struct RecurrentDriver {
    pub policy: GruPolicy,
    states: Vec<Vec<f32>>,
    pub threads: usize,
}

impl Driver for RecurrentDriver {
    fn act(&mut self, env: &TaskEnv, actions: &mut [f32]) {
        let rows = env.len();
        let width = env.obs_size();
        assert_eq!(self.policy.obs, width, "the policy was made for another observation");
        self.states.resize_with(rows, || vec![0.0; self.policy.hid]);
        let policy = &self.policy;
        run_parallel(self.threads, rows, &mut self.states, actions, |first, st, out| {
            let mut sc = Scratch::default();
            for (k, (h, a)) in st.iter_mut().zip(out.chunks_mut(ACTIONS)).enumerate() {
                let i = first + k;
                if env.fresh()[i] {
                    h.fill(0.0);
                }
                policy.step(h, &env.obs()[i * width..(i + 1) * width], a, &mut sc);
            }
        });
    }
}

/// Drives with a sensor and an actor on the base observation plus the sensor's features.
pub struct SensedDriver {
    pub policy: SensedPolicy,
    states: Vec<RobotSense>,
    pub threads: usize,
}

impl SensedDriver {
    pub fn new(policy: SensedPolicy, threads: usize) -> Self {
        Self { policy, states: Vec::new(), threads }
    }

    /// Probability that robot `i` is on slick floor, as its sensor said at the last step
    /// (None before the first step).
    pub fn p_slippery(&self, i: usize) -> Option<f32> {
        self.states.get(i).map(|s| sigmoid(s.last[SENSOR_FEATURES - 1]))
    }
}

impl Driver for SensedDriver {
    fn act(&mut self, env: &TaskEnv, actions: &mut [f32]) {
        let rows = env.len();
        let width = env.obs_size();
        let need = OBS + self.policy.sensor.window() * WINDOW_FEATURES;
        assert_eq!(width, need, "the sensor needs a window of {}", self.policy.sensor.window());
        let proto = self.policy.new_state();
        self.states.resize_with(rows, || proto.clone());
        let policy = &self.policy;
        run_parallel(self.threads, rows, &mut self.states, actions, |first, st, out| {
            let mut sc = Scratch::default();
            let mut sc2 = [Vec::new(), Vec::new()];
            let mut input = vec![0.0f32; OBS + SENSOR_FEATURES];
            for (k, (s, a)) in st.iter_mut().zip(out.chunks_mut(ACTIONS)).enumerate() {
                let i = first + k;
                let row = &env.obs()[i * width..(i + 1) * width];
                if env.fresh()[i] {
                    policy.clear(s);
                }
                let f = policy.features(s, row, &mut sc);
                s.last = f;
                input[..OBS].copy_from_slice(&row[..OBS]);
                input[OBS..].copy_from_slice(&f);
                match &policy.rec {
                    Some(g) => g.step(&mut s.ha, &input, a, &mut sc),
                    None => policy.actor.act(&input, a, &mut sc2),
                }
            }
        });
    }
}

/// Driver E (and E*): a driver with a sensor in front whose actor also sees the shared map
/// ([`MAP_FEATURES`] more inputs), with the hindsight sensor that makes the reports.
#[derive(Clone, Debug, PartialEq)]
pub struct MappedPolicy {
    /// The actor has `OBS + SENSOR_FEATURES + MAP_FEATURES` inputs.
    pub sensed: SensedPolicy,
    pub hind: Hindsight,
    pub map: MapConfig,
    /// Driver G (phase 6a): the actor also sees [`ANNOUNCE_FEATURES`] numbers from the
    /// mop announcements; the value is the time constant of their fading, in the header as
    /// `announce_tau`. `None`: driver E, files of phase 5.
    pub announce: Option<AnnounceConfig>,
}

impl MappedPolicy {
    /// Header `kind: mapped` with `sensed_bytes`, `hind_bytes`, `map`, `mode`; body: the sensed
    /// file, then the hindsight sensor (a linear mlp file).
    pub fn to_bytes(&self) -> Vec<u8> {
        let (sb, hb) =
            (self.sensed.to_bytes(), SensorNet::Window(self.hind.net.clone()).to_bytes());
        let situation =
            self.hind.situation.as_ref().map(|p| SensorNet::Window(p.clone()).to_bytes());
        let stb = situation.as_ref().map_or(0, |b| b.len());
        let mut out = format!(
            "{{\"format\":\"fleet_rl_policy\",\"version\":2,\"kind\":\"mapped\",\"sensed_bytes\":{},\"hind_bytes\":{},\"situation_bytes\":{},{}}}\n",
            sb.len(),
            hb.len(),
            stb,
            header_fields(&self.map)
        );
        if let Some(a) = &self.announce {
            out.pop();
            out.pop();
            out += &format!(",\"announce_tau\":{:?}}}\n", a.tau);
        }
        let mut out = out.into_bytes();
        out.extend(sb);
        out.extend(hb);
        if let Some(b) = situation {
            out.extend(b);
        }
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        let Some(nl) = bytes.iter().position(|&b| b == b'\n') else { return bad("no header line") };
        let Ok(header) = std::str::from_utf8(&bytes[..nl]) else {
            return bad("header is not text");
        };
        let num = |k: &str| field(header, k).and_then(|s| s.parse::<usize>().ok());
        let (Some(sb), Some(hb)) = (num("sensed_bytes"), num("hind_bytes")) else {
            return bad("sensed_bytes or hind_bytes");
        };
        let stb = num("situation_bytes").unwrap_or(0);
        if bytes.len() != nl + 1 + sb + hb + stb {
            return bad("mapped file has the wrong size");
        }
        let body = &bytes[nl + 1..];
        let announce = match field(header, "announce_tau") {
            Some(t) => Some(AnnounceConfig {
                tau: t.parse::<f32>().or_else(|_| bad("announce_tau"))?,
                ..AnnounceConfig::default()
            }),
            None => None,
        };
        let extra = MAP_FEATURES + announce.map_or(0, |_| ANNOUNCE_FEATURES);
        let sensed = SensedPolicy::from_bytes(&body[..sb], extra)?;
        let situation = if stb > 0 {
            match SensorNet::from_bytes(&body[sb + hb..])? {
                SensorNet::Window(p) => Some(p),
                _ => return bad("the situation net must be an mlp"),
            }
        } else {
            None
        };
        let SensorNet::Window(net) = SensorNet::from_bytes(&body[sb..sb + hb])? else {
            return bad("the hindsight sensor must be an mlp");
        };
        if net.obs != HIND_IN {
            return bad("the hindsight sensor has the wrong number of inputs");
        }
        let map = parse_header(header).map_err(PolicyError::Format)?;
        Ok(Self { sensed, hind: Hindsight { net, situation }, map, announce })
    }
}

/// Scores [`MappedPolicy`]: the groups and the imperfections of reporting can be set (the
/// defaults are those of the policy file and of the specification).
pub struct MappedDriver {
    pub policy: MappedPolicy,
    pub config: MapConfig,
    states: Vec<RobotSense>,
    pub maps: Option<SharedMaps>,
    /// Driver G: what is announced (share, errors, losses) and the announcements.
    pub announce: Option<AnnounceConfig>,
    pub announcer: Option<Announcer>,
    pub threads: usize,
}

impl MappedDriver {
    pub fn new(policy: MappedPolicy, threads: usize) -> Self {
        let config = policy.map;
        let announce = policy.announce;
        Self { policy, config, states: Vec::new(), maps: None, announce, announcer: None, threads }
    }

    /// Probability of slick floor under robot `i` from its own sensor at the last step.
    pub fn p_slippery(&self, i: usize) -> Option<f32> {
        self.states.get(i).map(|s| sigmoid(s.last[SENSOR_FEATURES - 1]))
    }
}

impl Driver for MappedDriver {
    fn act(&mut self, env: &TaskEnv, actions: &mut [f32]) {
        let rows = env.len();
        let width = env.obs_size();
        let sp = &self.policy.sensed;
        let need = OBS + sp.sensor.window() * WINDOW_FEATURES;
        assert_eq!(width, need, "the sensor needs a window of {}", sp.sensor.window());
        let (cfg, hind, threads) = (self.config, &self.policy.hind, self.threads);
        let maps = self.maps.get_or_insert_with(|| SharedMaps::new(cfg, hind.clone(), threads));
        maps.update(env);
        let maps = &*maps;
        let n_ann = if let Some(a) = self.announce {
            let ann = self.announcer.get_or_insert_with(|| Announcer::new(a));
            ann.update(env);
            ANNOUNCE_FEATURES
        } else {
            0
        };
        let announcer = self.announcer.as_ref();
        let proto = sp.new_state();
        self.states.resize_with(rows, || proto.clone());
        run_parallel(self.threads, rows, &mut self.states, actions, |first, st, out| {
            let mut sc = Scratch::default();
            let mut sc2 = [Vec::new(), Vec::new()];
            let mut input = vec![0.0f32; OBS + SENSOR_FEATURES + MAP_FEATURES + n_ann];
            for (k, (s, a)) in st.iter_mut().zip(out.chunks_mut(ACTIONS)).enumerate() {
                let i = first + k;
                let row = &env.obs()[i * width..(i + 1) * width];
                if env.fresh()[i] {
                    sp.clear(s);
                }
                let f = sp.features(s, row, &mut sc);
                s.last = f;
                input[..OBS].copy_from_slice(&row[..OBS]);
                input[OBS..OBS + SENSOR_FEATURES].copy_from_slice(&f);
                maps.features(
                    env,
                    i,
                    &mut input[OBS + SENSOR_FEATURES..OBS + SENSOR_FEATURES + MAP_FEATURES],
                );
                if let Some(an) = announcer {
                    an.features(env, i, &mut input[OBS + SENSOR_FEATURES + MAP_FEATURES..]);
                }
                match &sp.rec {
                    Some(g) => g.step(&mut s.ha, &input, a, &mut sc),
                    None => sp.actor.act(&input, a, &mut sc2),
                }
            }
        });
    }
}

/// Which extra observation a policy of this input width needs, for the common drivers.
pub fn extra_for_width(width: usize) -> Option<Extra> {
    match width {
        w if w == OBS => Some(Extra::default()),
        w if w == OBS + 1 => Some(Extra { here: true, ..Extra::default() }),
        w if w == OBS + 4 => Some(Extra { robot: true, ..Extra::default() }),
        w if w == OBS + 5 => Some(Extra { here: true, robot: true, ..Extra::default() }),
        w if w > OBS && (w - OBS).is_multiple_of(WINDOW_FEATURES) => {
            Some(Extra { window: (w - OBS) / WINDOW_FEATURES, ..Extra::default() })
        }
        _ => None,
    }
}

impl Hindsight {
    /// Load `PATH` (the hindsight net), `PATH.situation` (the net of the situation, if it
    /// exists) and `PATH.base` (the base rate of slick floor in the training data).
    pub fn load(path: &str) -> Result<(Self, f32), String> {
        let net = match Model::load(path).map_err(|e| e.to_string())? {
            Model::Mlp { policy, .. } => policy,
            _ => return Err("the hindsight sensor must be an mlp file".into()),
        };
        let situation = match std::fs::read(format!("{path}.situation")) {
            Ok(b) => match Model::from_bytes(&b).map_err(|e| e.to_string())? {
                Model::Mlp { policy, .. } => Some(policy),
                _ => return Err("the situation net must be an mlp file".into()),
            },
            Err(_) => None,
        };
        let base = std::fs::read_to_string(format!("{path}.base"))
            .map_err(|e| e.to_string())?
            .trim()
            .parse::<f32>()
            .map_err(|e| e.to_string())?;
        Ok((Self { net, situation }, base))
    }
}
