//! Plain inference of a trained MLP from a file, without any learning library.
//!
//! File format: one JSON line, then little-endian `f32`:
//!
//! ```text
//! {"format":"fleet_rl_policy","version":1,"obs":67,"layers":[128,128],"activation":"tanh","actions":2,"normalise":true}\n
//! ```
//!
//! then, if `normalise` is true, `obs` means and `obs` standard deviations; then for each
//! layer (the hidden sizes in `layers`, then the output of `actions` units) the weight
//! matrix row by row (outputs x inputs) and the biases. Inputs are `(x - mean) / std`
//! clipped to +-10. The output is the mean action, squashed with `tanh`.

use crate::env::{ACTIONS, Driver, Extra, TaskEnv};
use crate::score::Family;

#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub inputs: usize,
    pub outputs: usize,
    /// Row by row, `outputs` rows of `inputs`.
    pub weights: Vec<f32>,
    pub bias: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Tanh,
    Relu,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Policy {
    pub obs: usize,
    pub activation: Activation,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub normalise: bool,
    /// Hidden layers, then the output layer.
    pub layers: Vec<Layer>,
}

#[derive(Debug)]
pub enum PolicyError {
    Io(std::io::Error),
    Format(String),
}

impl std::fmt::Display for PolicyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "{e}"),
            Self::Format(s) => write!(f, "bad policy file: {s}"),
        }
    }
}

impl std::error::Error for PolicyError {}

impl From<std::io::Error> for PolicyError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// The text after `"key":` up to the next `,` or `}` (arrays kept whole).
pub(crate) fn field<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":");
    let start = header.find(&pat)? + pat.len();
    let rest = header[start..].trim_start();
    let end = if rest.starts_with('[') {
        rest.find(']')? + 1
    } else if let Some(quoted) = rest.strip_prefix('"') {
        quoted.find('"')? + 2
    } else {
        rest.find([',', '}'])?
    };
    Some(rest[..end].trim())
}

pub(crate) fn bad<T>(s: &str) -> Result<T, PolicyError> {
    Err(PolicyError::Format(s.to_string()))
}

impl Policy {
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self, PolicyError> {
        Self::from_bytes(&std::fs::read(path)?)
    }

    pub fn save(&self, path: impl AsRef<std::path::Path>) -> Result<(), PolicyError> {
        Ok(std::fs::write(path, self.to_bytes())?)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PolicyError> {
        Self::parse(bytes, false)
    }

    /// Version 1 files (`v2 == false`), or also version 2 files of kind `mlp` (`v2 == true`;
    /// whether their output is linear is read by [`crate::model`]).
    pub(crate) fn parse(bytes: &[u8], v2: bool) -> Result<Self, PolicyError> {
        let Some(nl) = bytes.iter().position(|&b| b == b'\n') else { return bad("no header line") };
        let Ok(header) = std::str::from_utf8(&bytes[..nl]) else {
            return bad("header is not text");
        };
        if field(header, "format") != Some("\"fleet_rl_policy\"") {
            return bad("format is not fleet_rl_policy");
        }
        match (field(header, "version"), v2) {
            (Some("1"), _) => {}
            (Some("2"), true) if field(header, "kind") == Some("\"mlp\"") => {}
            _ => return bad("unsupported version"),
        }
        let Some(obs) = field(header, "obs").and_then(|s| s.parse::<usize>().ok()) else {
            return bad("obs");
        };
        let Some(actions) = field(header, "actions").and_then(|s| s.parse::<usize>().ok()) else {
            return bad("actions");
        };
        let activation = match field(header, "activation") {
            Some("\"tanh\"") => Activation::Tanh,
            Some("\"relu\"") => Activation::Relu,
            _ => return bad("activation must be tanh or relu"),
        };
        let normalise = match field(header, "normalise") {
            Some("true") => true,
            Some("false") => false,
            _ => return bad("normalise"),
        };
        let Some(list) = field(header, "layers") else { return bad("layers") };
        let hidden: Vec<usize> = list
            .trim_matches(['[', ']'])
            .split(',')
            .filter(|s| !s.trim().is_empty())
            .map(|s| s.trim().parse())
            .collect::<Result<_, _>>()
            .or_else(|_| bad("layers"))?;
        let mut sizes = vec![obs];
        sizes.extend(&hidden);
        sizes.push(actions);
        let mut want = if normalise { 2 * obs } else { 0 };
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
        let layers = sizes
            .windows(2)
            .map(|w| Layer {
                inputs: w[0],
                outputs: w[1],
                weights: take(w[0] * w[1]),
                bias: take(w[1]),
            })
            .collect();
        Ok(Self { obs, activation, mean, std, normalise, layers })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let hidden: Vec<String> =
            self.layers[..self.layers.len() - 1].iter().map(|l| l.outputs.to_string()).collect();
        let header = format!(
            "{{\"format\":\"fleet_rl_policy\",\"version\":1,\"obs\":{},\"layers\":[{}],\"activation\":\"{}\",\"actions\":{},\"normalise\":{}}}\n",
            self.obs,
            hidden.join(","),
            match self.activation {
                Activation::Tanh => "tanh",
                Activation::Relu => "relu",
            },
            self.layers.last().map_or(0, |l| l.outputs),
            self.normalise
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
        for l in &self.layers {
            put(&l.weights);
            put(&l.bias);
        }
        out
    }

    /// Widest layer, for the size of the scratch buffers.
    pub fn width(&self) -> usize {
        self.layers.iter().map(|l| l.outputs).chain([self.obs]).max().unwrap_or(0)
    }

    /// The mean action for one observation. `scratch` holds two buffers of `width()`.
    pub fn act(&self, obs: &[f32], out: &mut [f32], scratch: &mut [Vec<f32>; 2]) {
        self.act_with(obs, out, scratch, true);
    }

    /// As `act`; with `squash == false` the output layer is linear (version 2 files).
    pub fn act_with(
        &self,
        obs: &[f32],
        out: &mut [f32],
        scratch: &mut [Vec<f32>; 2],
        squash: bool,
    ) {
        let [a, b] = scratch;
        a.clear();
        a.extend(
            obs.iter().zip(self.mean.iter().zip(&self.std)).map(|(x, (m, s))| {
                if self.normalise { ((x - m) / s).clamp(-10.0, 10.0) } else { *x }
            }),
        );
        run_layers(&self.layers, self.activation, squash, a, b);
        out.copy_from_slice(&a[..out.len()]);
    }
}

/// Dense layers: `a` holds the input and, at the end, the output; `b` is scratch. The last
/// layer is tanh if `squash`, else linear.
pub(crate) fn run_layers(
    layers: &[Layer],
    activation: Activation,
    squash: bool,
    a: &mut Vec<f32>,
    b: &mut Vec<f32>,
) {
    let last = layers.len() - 1;
    for (k, l) in layers.iter().enumerate() {
        b.clear();
        for o in 0..l.outputs {
            let row = &l.weights[o * l.inputs..(o + 1) * l.inputs];
            let mut sum = l.bias[o];
            for (w, x) in row.iter().zip(a.iter()) {
                sum += w * x;
            }
            b.push(if k == last {
                if squash { sum.tanh() } else { sum }
            } else {
                match activation {
                    Activation::Tanh => sum.tanh(),
                    Activation::Relu => sum.max(0.0),
                }
            });
        }
        std::mem::swap(a, b);
    }
}

/// Drives with a policy, from `obs()`.
pub struct PolicyDriver {
    pub policy: Policy,
    pub threads: usize,
}

impl PolicyDriver {
    pub fn new(policy: Policy, threads: usize) -> Self {
        Self { policy, threads }
    }
}

impl Driver for PolicyDriver {
    fn act(&mut self, env: &TaskEnv, actions: &mut [f32]) {
        let rows = env.len();
        let policy = &self.policy;
        let width = env.obs_size();
        assert_eq!(policy.obs, width, "the policy was made for another observation");
        let work = |first: usize, out: &mut [f32]| {
            let mut scratch =
                [Vec::with_capacity(policy.width()), Vec::with_capacity(policy.width())];
            for (k, a) in out.chunks_mut(ACTIONS).enumerate() {
                let i = first + k;
                policy.act(&env.obs()[i * width..(i + 1) * width], a, &mut scratch);
            }
        };
        let threads = self.threads.clamp(1, rows.max(1));
        if threads == 1 {
            work(0, actions);
            return;
        }
        let per = rows.div_ceil(threads);
        std::thread::scope(|s| {
            for (c, out) in actions.chunks_mut(per * ACTIONS).enumerate() {
                let work = &work;
                s.spawn(move || work(c * per, out));
            }
        });
    }
}

/// A policy as a family: the knob is boldness, one minus the caution fixed in the
/// environment, so that more means faster and more incidents as for the rules.
pub struct PolicyFamily {
    pub name: String,
    pub policy: crate::model::Model,
    pub grip_known: bool,
    pub extra: Extra,
    pub threads: usize,
}

impl Family for PolicyFamily {
    fn name(&self) -> String {
        self.name.clone()
    }
    fn driver(&self, _knob: f32) -> Box<dyn Driver> {
        self.policy.driver(self.threads)
    }
    fn caution(&self, knob: f32) -> Option<f32> {
        Some(1.0 - knob)
    }
    fn grip_known(&self) -> bool {
        self.grip_known
    }
    fn extra(&self) -> Extra {
        // What the model itself needs (the window of a sensor), besides what was asked for.
        Extra { window: self.extra.window.max(self.policy.window()), ..self.extra }
    }
    fn knob_range(&self) -> (f32, f32) {
        (0.0, 1.0)
    }
    fn log_knob(&self) -> bool {
        false
    }
}
