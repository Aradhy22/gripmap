//! The exported policy: normalise, tanh network, tanh on the mean. Also the file format.
//!
//! File: one JSON header line, then little-endian f32: observation means, observation
//! standard deviations, then for each layer the weights row by row (outputs x inputs) and
//! the biases. Input is `(x - mean) / std` clipped to +-10; the output is `tanh(mean action)`.

use crate::mlp::{Mlp, with_buf, with_workspace};
use rayon::prelude::*;

pub const OBS_CLIP: f32 = 10.0;

#[derive(Clone, Debug)]
pub struct Policy {
    pub net: Mlp,
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    pub clip: f32,
}

impl Policy {
    /// Deterministic actions for `n` observations (squashed mean), in parallel.
    pub fn act(&self, obs: &[f32], n: usize, out: &mut [f32]) {
        let (od, ad) = (self.net.in_size(), self.net.out_size());
        const C: usize = 48;
        let norm =
            crate::stats::Norm { mean: self.mean.clone(), std: self.std.clone(), clip: self.clip };
        out[..n * ad].par_chunks_mut(C * ad).zip(obs[..n * od].par_chunks(C * od)).for_each(
            |(o, x)| {
                with_workspace(&self.net.dims, C, |ws| {
                    with_buf(C * od, |xn| {
                        let m = o.len() / ad;
                        for r in 0..m {
                            norm.apply(&x[r * od..(r + 1) * od], &mut xn[r * od..(r + 1) * od]);
                        }
                        self.net.forward(&xn[..m * od], m, ws);
                        for (ov, mv) in o.iter_mut().zip(&ws.act[self.net.n_layers() - 1][..m * ad])
                        {
                            *ov = mv.tanh();
                        }
                    })
                })
            },
        );
    }

    pub fn header(&self) -> String {
        let d = &self.net.dims;
        let layers: Vec<String> = d[1..d.len() - 1].iter().map(|h| h.to_string()).collect();
        format!(
            "{{\"format\":\"fleet_rl_policy\",\"version\":1,\"obs\":{},\"layers\":[{}],\"activation\":\"tanh\",\"actions\":{},\"normalise\":true}}\n",
            d[0],
            layers.join(","),
            d[d.len() - 1]
        )
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = self.header().into_bytes();
        for v in self.mean.iter().chain(&self.std).chain(&self.net.params) {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b
    }

    pub fn save(&self, path: &str) -> std::io::Result<()> {
        std::fs::write(path, self.to_bytes())
    }

    /// Read a file written by `to_bytes` (any number of hidden layers).
    pub fn from_bytes(bytes: &[u8]) -> Result<Policy, String> {
        let nl = bytes.iter().position(|&b| b == b'\n').ok_or("no header line")?;
        let head = std::str::from_utf8(&bytes[..nl]).map_err(|e| e.to_string())?;
        let num = |key: &str| -> Result<usize, String> {
            let p = head.find(key).ok_or(format!("missing {key}"))? + key.len();
            let end = head[p..].find([',', '}']).unwrap();
            head[p..p + end].trim().parse::<usize>().map_err(|e| e.to_string())
        };
        if !head.contains("\"format\":\"fleet_rl_policy\"") || num("\"version\":")? != 1 {
            return Err("not a fleet_rl_policy version 1 file".into());
        }
        let obs = num("\"obs\":")?;
        let actions = num("\"actions\":")?;
        let p = head.find("\"layers\":[").ok_or("missing layers")? + 10;
        let end = head[p..].find(']').unwrap();
        let mut dims = vec![obs];
        for s in head[p..p + end].split(',').filter(|s| !s.trim().is_empty()) {
            dims.push(s.trim().parse::<usize>().map_err(|e| e.to_string())?);
        }
        dims.push(actions);
        let floats: Vec<f32> =
            bytes[nl + 1..].as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let np: usize = (0..dims.len() - 1).map(|l| dims[l + 1] * (dims[l] + 1)).sum();
        if floats.len() != 2 * obs + np {
            return Err(format!("expected {} floats, found {}", 2 * obs + np, floats.len()));
        }
        Ok(Policy {
            mean: floats[..obs].to_vec(),
            std: floats[obs..2 * obs].to_vec(),
            net: Mlp::from_params(&dims, floats[2 * obs..].to_vec()),
            clip: OBS_CLIP,
        })
    }
}
