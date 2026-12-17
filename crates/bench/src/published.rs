//! The published results (phase 5, `docs/results/phase5/RESULTS.md`, column "validation-chosen
//! setting"; F0 from phase 3) and the runs that made them.
//!
//! Every run was made by `score_p5` (`crates/train/examples/score_p5.rs`, commands in
//! `docs/results/phase5/training_notes.md`, `run_step4.sh`): the caution setting chosen on the
//! validation worlds (64 worlds from index 0 of `Split::Test`, 10 robots each, `find_setting`
//! with 10 000 trips), then 20 000 trips on the test worlds (64 worlds from index 100 000). The
//! per-world sums of those runs are in `data/phase5_chosen.tsv` and the pooled table printed by
//! `compare_p5` in `data/phase5_table.tsv`.

use crate::stats::Rows;

pub const CHOSEN: &str = include_str!("../data/phase5_chosen.tsv");
pub const TABLE: &str = include_str!("../data/phase5_table.tsv");

/// How a run is made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Tuned rules without floor knowledge.
    A,
    /// Tuned rules with the shared map.
    APlus,
    F0,
    /// A policy file in `models/`; `known`: the true grip ahead; `group`: sharing group size.
    Policy {
        file: &'static str,
        known: bool,
        group: Option<usize>,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct Run {
    /// Name in `data/phase5_chosen.tsv`.
    pub name: &'static str,
    pub kind: Kind,
}

/// A line of the table: a driver with one or more seeds.
#[derive(Clone, Copy, Debug)]
pub struct Row {
    /// Name in `data/phase5_table.tsv` (None for F0, which is not in that table).
    pub key: Option<&'static str>,
    pub label: &'static str,
    pub runs: &'static [Run],
}

const fn pol(name: &'static str, file: &'static str, known: bool, group: Option<usize>) -> Run {
    Run { name, kind: Kind::Policy { file, known, group } }
}

pub const ROWS: &[Row] = &[
    Row {
        key: Some("A"),
        label: "A (rules, no floor knowledge)",
        runs: &[Run { name: "A", kind: Kind::A }],
    },
    Row {
        key: Some("Aplus"),
        label: "A+ (rules + shared map)",
        runs: &[Run { name: "Aplus", kind: Kind::APlus }],
    },
    Row {
        key: Some("C"),
        label: "C (3 seeds)",
        runs: &[
            pol("C1", "C1.policy", false, None),
            pol("C2", "C2.policy", false, None),
            pol("C3", "C3.policy", false, None),
        ],
    },
    Row {
        key: Some("D"),
        label: "D (3 seeds, grip sensor)",
        runs: &[
            pol("D1", "D1.policy", false, None),
            pol("D2", "D2.policy", false, None),
            pol("D3", "D3.policy", false, None),
        ],
    },
    Row {
        key: Some("Eown"),
        label: "E-own (E, group of 1; 3 seeds)",
        runs: &[
            pol("E1_g1", "E1.policy", false, Some(1)),
            pol("E2_g1", "E2.policy", false, Some(1)),
            pol("E3_g1", "E3.policy", false, Some(1)),
        ],
    },
    Row {
        key: Some("E10"),
        label: "E (group of 10; 3 seeds)",
        runs: &[
            pol("E1_g10", "E1.policy", false, Some(10)),
            pol("E2_g10", "E2.policy", false, Some(10)),
            pol("E3_g10", "E3.policy", false, Some(10)),
        ],
    },
    Row {
        key: Some("Estar"),
        label: "E* (perfect map; not possible on a robot)",
        runs: &[pol("Estar1", "Estar1.policy", false, Some(10))],
    },
    Row {
        key: None,
        label: "F0 (rules, true grip ahead; phase 3)",
        runs: &[Run { name: "F0", kind: Kind::F0 }],
    },
    Row {
        key: Some("F"),
        label: "F (3 seeds, true grip ahead; not possible on a robot)",
        runs: &[
            pol("F1", "F1.policy", true, None),
            pol("F2", "F2.policy", true, None),
            pol("F3", "F3.policy", true, None),
        ],
    },
];

/// Published numbers of a table line, as printed.
#[derive(Clone, Debug, PartialEq)]
pub struct Printed {
    pub speed: f64,
    pub speed_ci: (f64, f64),
    pub incidents: f64, // share, not percent
    pub incidents_ci: (f64, f64),
}

fn pair(s: &str) -> (f64, f64) {
    let s = s.trim_matches(|c| c == '[' || c == ']');
    let (a, b) = s.split_once(',').unwrap();
    (a.trim().parse().unwrap(), b.trim().parse().unwrap())
}

pub fn printed(key: &str) -> Option<Printed> {
    TABLE.lines().find_map(|l| {
        let f: Vec<&str> = l.split('\t').collect();
        if f.first() != Some(&key) {
            return None;
        }
        let pct = |s: &str| s.trim_end_matches('%').parse::<f64>().unwrap() / 100.0;
        let (a, b) = (pair(f[3]), pair(f[6]));
        Some(Printed {
            speed: f[2].parse().unwrap(),
            speed_ci: a,
            incidents: pct(f[5]),
            incidents_ci: (b.0 / 100.0, b.1 / 100.0),
        })
    })
}

/// F0 of phase 3 (`docs/results/phase3/rules_score.txt`): the knob (the file prints 7.349; the
/// validation search repeated gives 7.3488717, and with the rounded 7.349 the incidents come out
/// as 0.73% instead of 0.8%) and the printed numbers.
pub const F0_KNOB: f32 = 7.3488717;
pub fn f0_printed() -> Printed {
    Printed {
        speed: 1.111,
        speed_ci: (1.103, 1.119),
        incidents: 0.008,
        incidents_ci: (0.006, 0.010),
    }
}

/// Stored rows and header of one run.
#[derive(Clone, Debug)]
pub struct Stored {
    /// The caution c printed in the result file (3 decimals), and whether 1% was bracketed.
    pub c: f32,
    pub bracketed: bool,
    pub validation_speed_at_1pct: f32,
    pub rows: Rows,
}

pub fn stored(name: &str) -> Option<Stored> {
    let mut out: Option<Stored> = None;
    let mut inside = false;
    for l in CHOSEN.lines() {
        if let Some(h) = l.strip_prefix("#run\t") {
            let f: Vec<&str> = h.split('\t').collect();
            inside = f[0] == name;
            if inside {
                let cb: Vec<&str> = f[1].split(' ').collect();
                out = Some(Stored {
                    c: cb[0].parse().unwrap(),
                    bracketed: cb[1] == "true",
                    validation_speed_at_1pct: f[2].parse().unwrap(),
                    rows: vec![],
                });
            }
        } else if inside && !l.starts_with('#') {
            let f: Vec<&str> = l.split('\t').collect();
            let r = out.as_mut().unwrap();
            let w: usize = f[1].parse().unwrap();
            assert_eq!(w, r.rows.len());
            r.rows.push([f[2].parse().unwrap(), f[3].parse().unwrap(), f[4].parse().unwrap()]);
        }
    }
    out
}

/// The validation-chosen knob of every published run, in full precision (the result files print
/// only the caution c with 3 decimals). `knob = 1 - c` for policies, the corner allowance
/// for rules. Found again by repeating the validation search of `score_p5`: A, A+ and D1 by the whole
/// search (`table --settings-only`), the others from the printed curve with two measurements
/// (`table --settings-fast`, checked against the whole search on D1); F and E* never crossed 1%
/// and sit at the end of the knob range, 1.0. Every one prints as the caution of the result file.
pub const KNOBS: &[(&str, f32)] = &[
    ("A", 1.1124096),
    ("Aplus", 1.3063182),
    ("C1", 0.23007026),
    ("C2", 0.2015763),
    ("C3", 0.101348236),
    ("D1", 0.42315552),
    ("D2", 0.31461883),
    ("D3", 0.20850632),
    ("E1_g10", 0.6039149),
    ("E2_g10", 0.49694344),
    ("E3_g10", 0.60219616),
    ("E1_g1", 0.11996047),
    ("E2_g1", 0.4044413),
    ("E3_g1", 0.40591648),
    ("Estar1", 1.0),
    ("F1", 1.0),
    ("F2", 1.0),
    ("F3", 1.0),
];

pub fn knob(name: &str) -> Option<f32> {
    if name == "F0" {
        return Some(F0_KNOB);
    }
    KNOBS.iter().find(|k| k.0 == name).map(|k| k.1)
}

/// The knob from the printed caution when the full value is not known: `1 - c`.
pub fn knob_from_printed(name: &str) -> Option<f32> {
    stored(name).map(|s| 1.0 - s.c)
}

/// The validation curve printed in the result file of a run: (caution c, speed, incidents as a share),
/// with the rounding of the file (c 3 decimals, incidents 2 decimals of a percent).
pub fn curve(name: &str) -> Vec<(f32, f32, f32)> {
    CHOSEN
        .lines()
        .filter_map(|l| {
            let f: Vec<&str> = l.strip_prefix("#curve\t")?.split('\t').collect();
            (f[0] == name).then(|| {
                (f[1].parse().unwrap(), f[2].parse().unwrap(), f[3].parse::<f32>().unwrap() / 100.0)
            })
        })
        .collect()
}
