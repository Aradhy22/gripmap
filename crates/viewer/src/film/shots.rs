//! The shots of docs/FILM.md as data: stage, driver, stretch of time, speed of time, camera.

use std::path::{Path, PathBuf};

use bevy::math::Vec3;
use fleet_sim::CONTROL_STEP;

use super::camera::{Anchor, Pose, Rig, blocked};
use super::render::FPS;
use super::stage::{DriverKind, Plan, Run};
use super::track::Track;
use crate::layout::Layout;
use crate::sim::Sim;

/// A moment of the run: absolute, relative to the safety system cutting in, or to the end.
#[derive(Clone, Copy, Debug)]
pub enum T {
    Abs(f32),
    Trigger(f32),
    End(f32),
}

/// Slow motion around the trigger: from `before` s before it to `after` s after it (simulated
/// time) at this fraction of real speed, with eased ramps of `ramp` s on either side.
#[derive(Clone, Copy, Debug)]
pub struct Slow {
    pub before: f32,
    pub after: f32,
    pub scale: f32,
    pub ramp: f32,
}

#[derive(Clone, Copy, Debug)]
pub enum DriverDef {
    /// Tuned rules without floor knowledge, at the knob chosen on validation worlds.
    A,
    C1,
    D1,
    F1,
    /// A fixed speed, m/s.
    Const(f32),
    /// D (seed 1) trained for this many million steps (runs/film/policies).
    DAt(u32),
    /// E1 (driver with grip sensor and shared map) with robots in groups of 2, caution 0.396.
    EShared,
    /// The same policy and caution with a group of one: it reads only its own reports.
    EOwn,
}

impl DriverDef {
    pub fn kind(self) -> DriverKind {
        let pol = |f: &str, caution: f32, known: bool| DriverKind::Policy {
            file: f.into(),
            caution,
            known,
        };
        match self {
            DriverDef::A => DriverKind::A,
            DriverDef::C1 => pol("C1.policy", 0.77, false),
            DriverDef::D1 => pol("D1.policy", 0.577, false),
            DriverDef::F1 => pol("F1.policy", 0.0, true),
            DriverDef::Const(v) => DriverKind::Constant(v),
            DriverDef::EShared => {
                DriverKind::Mapped { file: "E1.policy".into(), caution: 0.396, group: 2 }
            }
            DriverDef::EOwn => {
                DriverKind::Mapped { file: "E1.policy".into(), caution: 0.396, group: 1 }
            }
            DriverDef::DAt(m) => {
                let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../runs/film/policies");
                pol(&dir.join(format!("d1_{m}M.policy")).to_string_lossy(), 0.577, false)
            }
        }
    }

    pub fn label(self) -> String {
        match self {
            DriverDef::A => "A (tuned rules, knob 1.112)".into(),
            DriverDef::C1 => "C1 (policy, caution 0.77)".into(),
            DriverDef::D1 => "D1 (policy with grip sensor, caution 0.577)".into(),
            DriverDef::F1 => "F1 (policy given the true grip ahead, caution 0.0)".into(),
            DriverDef::Const(v) => format!("fixed speed {v} m/s"),
            DriverDef::DAt(m) => format!("D seed 1 after {m} million steps (caution 0.577)"),
            DriverDef::EShared => {
                "E1 (policy with grip sensor and the shared map, robots in groups of 2, caution 0.396)".into()
            }
            DriverDef::EOwn => {
                "E1 as E-own (same policy and caution 0.396, a group of one: only its own reports)".into()
            }
        }
    }
}

pub struct Clip {
    pub name: &'static str,
    pub shot: u8,
    pub what: &'static str,
    /// Typical or rare, with the rate from the results.
    pub rate: &'static str,
    pub wet: bool,
    /// Where the person steps in: metres into the wet stretch (negative: before it).
    pub stop: Option<f32>,
    pub start_x: f32,
    pub driver: DriverDef,
    pub start: T,
    pub end: T,
    pub slow: Option<Slow>,
    pub rig: Rig,
    pub person: bool,
    /// The 0.70 m line on the floor (overhead cameras only).
    pub limit: bool,
    /// Also render a version with the dashboard.
    pub panels: bool,
    pub hidden: bool,
    /// Payload on the deck, kg, and whether a soft key light is added (the hero shots).
    pub payload: f32,
    pub key: bool,
    /// The fleet of the viewer's traffic mode instead of the stage: robots, seed, robot followed.
    pub fleet: Option<(usize, u64, usize)>,
    /// Simulated seconds per video second (time lapse).
    pub speed: f32,
    /// Shot 12: a second robot, the newcomer, starts after this many seconds from further back, the
    /// robot of the clip is then the scout with the person's stop. Seed index of the validation
    /// world (`Split::Test`, below the test worlds), age of the mop in seconds.
    pub pair: Option<f32>,
    pub seed_idx: u64,
    pub age: f32,
    /// The camera and the dashboard follow the newcomer, and the map layer is shown.
    pub follow: bool,
    pub map: bool,
    /// How the example was picked, for the telemetry file.
    pub selection: &'static str,
}

pub const STOP_STORY: f32 = 2.3;
/// Stop 0.25 m before the wet stretch, where D has felt nothing yet.
pub const STOP_FIRST: f32 = -0.25;

/// A clip ready to render: the whole run, the simulated time of every frame, the camera.
pub struct Built {
    pub clip: &'static Clip,
    pub track: Track,
    pub frames: u32,
    /// Displayed simulated time of every frame.
    pub sim_t: Vec<f32>,
    pub robot_hidden: bool,
    pub kind: DriverKind,
    pub plan: Plan,
    /// The track of the newcomer, for the camera, when the clip follows it.
    pub view: Option<Track>,
}

impl Clip {
    pub fn plan(&self) -> Plan {
        match self.stop {
            Some(m) => Plan::stop_at(self.wet, self.start_x, m),
            None => Plan::free(self.wet, self.start_x),
        }
        .with_payload(self.payload)
        .with_age(self.age)
        .with_pair(self.pair.map(|hold| super::stage::Pair {
            hold,
            seed: fleet_sim::variety::world_seed(0, fleet_sim::Split::Test, self.seed_idx),
        }))
    }

    pub fn build(&'static self, layout: &Layout, models: &Path) -> Result<Built, String> {
        let plan = self.plan();
        let kind = self.driver.kind();
        let limit =
            if matches!(self.driver, DriverDef::Const(v) if v < 0.05) { 30.0 } else { 60.0 };
        let track = match self.fleet {
            Some((n, seed, sel)) => {
                let secs = match self.end {
                    T::Abs(a) => a + 2.0,
                    _ => 60.0,
                };
                Track::record_fleet(layout, seed, n, sel, secs)?
            }
            None => Track::record(layout, plan, &kind, models, limit)?,
        };
        let at = |t: T| -> f32 {
            match t {
                T::Abs(a) => a,
                T::Trigger(o) => track.trigger.map_or(0.0, |(t, _)| t) + o,
                T::End(o) => track.duration() + o,
            }
        };
        let (a, b) = (at(self.start).max(0.0), at(self.end));
        let a = (a / CONTROL_STEP).round() * CONTROL_STEP;
        let trig = track.trigger.map_or(0.0, |(t, _)| t);
        let scale = |t: f32| -> f32 {
            let Some(s) = self.slow else { return 1.0 };
            let (lo, hi) = (trig - s.before, trig + s.after);
            let up = super::camera::smooth((t - (lo - s.ramp)) / s.ramp);
            let down = super::camera::smooth((t - hi) / s.ramp);
            let w = up * (1.0 - down);
            1.0 + (s.scale - 1.0) * w
        };
        let mut sim_t = vec![a];
        let mut t = a;
        while t < b && sim_t.len() < 60 * FPS as usize {
            t += scale(t) * self.speed / FPS as f32;
            sim_t.push(t);
        }
        let frames = sim_t.len() as u32;
        let view = (self.follow && !track.others.is_empty()).then(|| track.following(0));
        Ok(Built { clip: self, track, frames, sim_t, robot_hidden: self.hidden, kind, plan, view })
    }
}

impl Built {
    /// The track the camera and the numbers of the clip follow.
    pub fn cam_track(&self) -> &Track {
        self.view.as_ref().unwrap_or(&self.track)
    }

    pub fn camera_pose(&self, f: u32, track: &Track, layout: &Layout) -> Pose {
        let dur = self.frames as f32 / FPS as f32;
        let mut p = self.clip.rig.pose(f as f32 / FPS as f32, dur, self.sim_t[f as usize], track);
        // Rigs that follow the robot are pulled in towards it where a rack or a pallet is in the way
        // (continuously, so there is no jump).
        if matches!(self.clip.rig, Rig::Chase { .. } | Rig::LowFront { .. })
            && blocked(layout, p.pos)
        {
            let anchor = Vec3::new(p.look.x, p.pos.y, p.look.z);
            let mut k = 1.0;
            while k > 0.0 && blocked(layout, anchor.lerp(p.pos, k)) {
                k -= 0.02;
            }
            p.pos = anchor.lerp(p.pos, k.max(0.0));
        }
        p
    }

    /// Walk the whole camera path: never inside a rack, a pallet or a wall, never right
    /// on top of the robot (except the wheel close-up), never rolled.
    pub fn check_cameras(&self, layout: &Layout, track: &Track) -> Result<(), String> {
        let close_ok = matches!(self.clip.rig, Rig::Wheel { .. });
        for f in 0..self.frames {
            let p = self.camera_pose(f, track, layout);
            if blocked(layout, p.pos) {
                return Err(format!(
                    "{}: camera inside a solid at frame {f}: ({:.2}, {:.2}, {:.2})",
                    self.clip.name, p.pos.x, -p.pos.z, p.pos.y
                ));
            }
            let s = track.at(self.sim_t[f as usize]);
            let d = (p.pos.x - s.x).hypot(-p.pos.z - s.y);
            if !close_ok && !self.robot_hidden && d < 0.7 && p.pos.y < 0.9 {
                return Err(format!("{}: camera on the robot at frame {f}", self.clip.name));
            }
            if !p.pos.is_finite() || !p.look.is_finite() {
                return Err(format!("{}: camera not finite at frame {f}", self.clip.name));
            }
        }
        Ok(())
    }

    pub fn make_sim(&self, layout: &Layout, models: &Path) -> Result<Sim, String> {
        let mut sim = match self.clip.fleet {
            Some((n, seed, sel)) => {
                let mut sim = Sim::fleet(n, seed, layout)?;
                sim.select(sel);
                sim
            }
            None => {
                let mut sim = Sim::film(layout, Run::new(layout, self.plan, &self.kind, models)?);
                if self.view.is_some() {
                    sim.select(1);
                }
                sim
            }
        };
        // The viewer's fixed step shows the state one control step behind its own clock:
        // start one step ahead of the first displayed time.
        let steps = (self.sim_t[0] / CONTROL_STEP).round() as usize + 1;
        for _ in 0..steps {
            sim.step();
        }
        Ok(sim)
    }

    /// Facts about the run for the telemetry file (no outer braces, no trailing comma).
    pub fn summary(&self, track: &Track) -> String {
        let trip = track.trip.map_or("null".to_string(), |t| {
            format!(
                "{{\"incident\":\"{:?}\",\"time_s\":{:.2},\"mean_speed\":{:.3},\"route_m\":{:.2}}}",
                t.incident,
                t.time,
                t.speed(),
                t.length
            )
        });
        let trig = track.trigger.map_or("null".to_string(), |(t, at)| {
            format!("{{\"t_sim\":{t:.3},\"x\":{:.3},\"y\":{:.3}}}", at.0, at.1)
        });
        let selection = if self.clip.selection.is_empty() {
            String::new()
        } else {
            format!("\"selection\":\"{}\",", self.clip.selection)
        };
        let pair = self.plan.pair.map_or(String::new(), |p| {
            format!(
                "\"pair\":{{\"newcomer_waits_s\":{},\"world_seed\":{},\"seed_index\":{},\"mop_age_s\":{},\"scout_stop_into_stretch_m\":{}}},",
                p.hold, p.seed, self.clip.seed_idx, self.clip.age, self.clip.stop.unwrap_or(0.0)
            )
        });
        format!(
            "{selection}{pair}\"driver\":\"{}\",\"wet\":{},\"sim_start\":{:.3},\"trigger\":{trig},\"stop_distance_m\":{:.3},\"stop_limit_m\":0.7,\"stop_failed\":{},\"trip\":{trip},\"stage\":{{\"stretch_x\":[{},{}],\"stretch_y\":[{},{}],\"route\":[[{},{}],[{},{}],[{},{}]]}}",
            if self.clip.fleet.is_some() {
                "traffic (the fleet's route planner, not a trained driver)".to_string()
            } else {
                self.clip.driver.label()
            },
            self.clip.wet,
            self.sim_t[0],
            track.stop_distance,
            track.stop_failed,
            super::stage::WET_X.0,
            super::stage::WET_X.1,
            super::stage::WET_Y.0,
            super::stage::WET_Y.1,
            self.plan.start_x,
            super::stage::ROUTE[0].1,
            super::stage::ROUTE[1].0,
            super::stage::ROUTE[1].1,
            super::stage::ROUTE[2].0,
            super::stage::ROUTE[2].1,
        )
    }
}

// --- the table -------------------------------------------------------------------------

const TYPICAL: &str = "typical";

const fn side(y: f32) -> Rig {
    Rig::Side {
        y,
        height: 1.1,
        xs: (-3.0, 4.4),
        lead: 0.9,
        look_ahead: 0.9,
        look_h: 0.85,
        fov: 62.0,
    }
}
const SIDE: Rig = side(1.75);
const CHASE: Rig = Rig::Chase { back: 2.4, height: 1.2, side: 0.0, ahead: 1.2, fov: 52.0 };
const OVER: Rig = Rig::Overhead { at: Some((1.4, -0.3)), height: 9.0, fov: 50.0 };
const OVER_WIDE: Rig = Rig::Overhead { at: Some((0.2, 0.2)), height: 12.5, fov: 50.0 };
const FRONT: Rig = Rig::LowFront { ahead: 2.6, side: 1.0, height: 0.42, fov: 52.0 };
const WHEEL: Rig = Rig::Wheel { distance: 0.62, height: 0.17, az: 0.0, shift: 0.0, fov: 42.0 };
const HERO_WHEEL: Rig = Rig::Wheel { distance: 0.9, height: 0.3, az: 38.0, shift: 0.3, fov: 44.0 };

const SLOW_STORY: Slow = Slow { before: 0.9, after: 2.4, scale: 0.22, ramp: 0.6 };
const SLOW_WHEEL: Slow = Slow { before: 0.6, after: 1.6, scale: 0.12, ramp: 0.5 };

#[allow(clippy::too_many_arguments)]
const fn clip(
    name: &'static str,
    shot: u8,
    what: &'static str,
    rate: &'static str,
    wet: bool,
    stop: Option<f32>,
    driver: DriverDef,
    start: T,
    end: T,
    slow: Option<Slow>,
    rig: Rig,
    panels: bool,
) -> Clip {
    Clip {
        name,
        shot,
        what,
        rate,
        wet,
        stop,
        start_x: super::stage::START.0,
        driver,
        start,
        end,
        slow,
        rig,
        person: stop.is_some(),
        limit: matches!(rig, Rig::Overhead { .. }) && stop.is_some(),
        panels,
        hidden: false,
        payload: super::stage::PAYLOAD,
        key: false,
        fleet: None,
        speed: 1.0,
        pair: None,
        seed_idx: 0,
        age: super::stage::AGE,
        follow: false,
        map: false,
        selection: "",
    }
}

const S: Option<f32> = Some(STOP_STORY);
const F: Option<f32> = Some(STOP_FIRST);
const WHOLE: (T, T) = (T::Abs(0.0), T::End(1.5));

pub static CLIPS: &[Clip] = &[
    // 01 hero: the robot alone, on a dry floor in the middle of the aisle.
    Clip {
        start_x: 1.2,
        payload: 0.0,
        key: true,
        ..clip(
            "01_hero_orbit",
            1,
            "The robot standing in the aisle, slow orbit; lidar turning, white light strip (idle).",
            TYPICAL,
            false,
            None,
            DriverDef::Const(0.0),
            T::Abs(0.0),
            T::Abs(22.0),
            None,
            Rig::Orbit {
                anchor: Anchor::Point(1.2, -0.5, 0.3),
                az: (200.0, 330.0),
                radius: (1.9, 1.6),
                height: (0.85, 0.7),
                fov: 40.0,
            },
            false,
        )
    },
    Clip {
        start_x: 1.2,
        payload: 0.0,
        key: true,
        ..clip(
            "01_hero_deck",
            1,
            "The deck from above: lidar, T-slot rails; slow orbit with the robot standing.",
            TYPICAL,
            false,
            None,
            DriverDef::Const(0.0),
            T::Abs(0.0),
            T::Abs(14.0),
            None,
            Rig::Orbit {
                anchor: Anchor::Point(1.2, -0.5, 0.3),
                az: (120.0, 200.0),
                radius: (1.5, 1.3),
                height: (1.7, 1.55),
                fov: 38.0,
            },
            false,
        )
    },
    Clip {
        start_x: -1.4,
        ..clip(
            "01_hero_wheel",
            1,
            "Front left wheel and the front of the robot, slowly driving at 0.5 m/s into the mopped stretch, its reflection in the wet floor (green light strip).",
            TYPICAL,
            true,
            None,
            DriverDef::Const(0.5),
            T::Abs(0.0),
            T::Abs(11.0),
            None,
            HERO_WHEEL,
            false,
        )
    },
    Clip {
        start_x: -5.5,
        ..clip(
            "01_hero_front",
            1,
            "The robot drives towards a low camera at 0.7 m/s and passes it.",
            TYPICAL,
            false,
            None,
            DriverDef::Const(0.7),
            T::Abs(0.0),
            T::Abs(9.0),
            None,
            Rig::Dolly {
                from: Vec3::new(0.2, 0.34, -1.0),
                to: Vec3::new(0.2, 0.34, -1.0),
                look_from: Vec3::new(-3.5, 0.3, 0.5),
                look_to: Vec3::new(-1.0, 0.3, 0.5),
                fov: 48.0,
            },
            false,
        )
    },
    // 02 the hall: empty, mopped floor, lamps reflected. The robot is not in the picture.
    Clip {
        hidden: true,
        ..clip(
            "02_hall_dolly",
            2,
            "Slow dolly down the empty aisle towards the freshly mopped stretch; lamps in the wet floor.",
            TYPICAL,
            true,
            None,
            DriverDef::Const(0.0),
            T::Abs(0.0),
            T::Abs(22.0),
            None,
            Rig::Dolly {
                from: Vec3::new(-10.6, 1.45, 0.9),
                to: Vec3::new(-1.2, 1.35, 0.7),
                look_from: Vec3::new(0.0, 0.5, 0.4),
                look_to: Vec3::new(6.0, 0.5, 0.3),
                fov: 50.0,
            },
            false,
        )
    },
    Clip {
        hidden: true,
        ..clip(
            "02_hall_high",
            2,
            "High wide view of the whole hall from a corner, the mopped stretch in the aisle.",
            TYPICAL,
            true,
            None,
            DriverDef::Const(0.0),
            T::Abs(0.0),
            T::Abs(16.0),
            None,
            Rig::Dolly {
                from: Vec3::new(-10.4, 8.6, 6.4),
                to: Vec3::new(-8.2, 8.9, 6.6),
                look_from: Vec3::new(1.5, 0.0, -0.3),
                look_to: Vec3::new(2.5, 0.0, -0.3),
                fov: 55.0,
            },
            false,
        )
    },
    Clip {
        hidden: true,
        ..clip(
            "02_hall_low",
            2,
            "Low across the wet stretch: the floor mirrors the lamps and the racks.",
            TYPICAL,
            true,
            None,
            DriverDef::Const(0.0),
            T::Abs(0.0),
            T::Abs(14.0),
            None,
            Rig::Dolly {
                from: Vec3::new(-1.6, 0.22, 2.7),
                to: Vec3::new(-0.6, 0.25, 2.8),
                look_from: Vec3::new(3.0, 0.1, 0.1),
                look_to: Vec3::new(4.2, 0.12, 0.2),
                fov: 52.0,
            },
            false,
        )
    },
    // 03 the problem: the same robot at 1.5 m/s, a person steps into the aisle.
    clip(
        "03_problem_dry_side",
        3,
        "Fixed speed 1.5 m/s on dry floor: the person steps in, the robot stops (0.36 m). Side tracking, slow motion.",
        "physics demonstration, not a driver",
        false,
        S,
        DriverDef::Const(1.5),
        T::Trigger(-3.4),
        T::Trigger(3.6),
        Some(SLOW_STORY),
        SIDE,
        false,
    ),
    clip(
        "03_problem_wet_side",
        3,
        "Fixed speed 1.5 m/s over the freshly mopped stretch: the person steps in, the robot slides past the 0.70 m limit and comes to rest after 1.03 m. Side tracking, slow motion.",
        "physics demonstration, not a driver",
        true,
        S,
        DriverDef::Const(1.5),
        T::Trigger(-3.4),
        T::Trigger(3.6),
        Some(SLOW_STORY),
        SIDE,
        false,
    ),
    clip(
        "03_problem_dry_overhead",
        3,
        "As the dry side view, seen from above with the 0.70 m line.",
        "physics demonstration, not a driver",
        false,
        S,
        DriverDef::Const(1.5),
        T::Trigger(-3.4),
        T::Trigger(3.6),
        Some(SLOW_STORY),
        OVER,
        true,
    ),
    clip(
        "03_problem_wet_overhead",
        3,
        "As the wet side view, seen from above with the 0.70 m line: the robot ends beyond it.",
        "physics demonstration, not a driver",
        true,
        S,
        DriverDef::Const(1.5),
        T::Trigger(-3.4),
        T::Trigger(3.6),
        Some(SLOW_STORY),
        OVER,
        true,
    ),
    clip(
        "03_problem_dry_wheel",
        3,
        "Front left wheel while the robot brakes on dry floor, slow motion: the tyre grips.",
        "physics demonstration, not a driver",
        false,
        S,
        DriverDef::Const(1.5),
        T::Trigger(-1.6),
        T::Trigger(2.4),
        Some(SLOW_WHEEL),
        WHEEL,
        false,
    ),
    clip(
        "03_problem_wet_wheel",
        3,
        "Front left wheel while the robot brakes on the wet stretch, slow motion: the tyre slides.",
        "physics demonstration, not a driver",
        true,
        S,
        DriverDef::Const(1.5),
        T::Trigger(-1.6),
        T::Trigger(2.4),
        Some(SLOW_WHEEL),
        WHEEL,
        false,
    ),
    // 04 blind and careful.
    clip(
        "04_A_chase",
        4,
        "Driver A (tuned rules, no floor knowledge): slow everywhere, stops in time.",
        "typical: A has 0.9% incidents on the test worlds",
        true,
        S,
        DriverDef::A,
        WHOLE.0,
        WHOLE.1,
        None,
        CHASE,
        true,
    ),
    clip(
        "04_A_overhead",
        4,
        "Driver A seen from above with the 0.70 m line.",
        "typical: A has 0.9% incidents on the test worlds",
        true,
        S,
        DriverDef::A,
        WHOLE.0,
        WHOLE.1,
        None,
        OVER_WIDE,
        true,
    ),
    // 05 learned, no floor knowledge.
    clip(
        "05_C_chase",
        5,
        "Driver C (policy without floor knowledge, c = 0.77): fast, does not slow for the wet stretch.",
        "stop failure at this place: rare (C1 fails 1.1% of trips overall; here a fresh mop and the person at a chosen place)",
        true,
        S,
        DriverDef::C1,
        WHOLE.0,
        WHOLE.1,
        None,
        CHASE,
        true,
    ),
    clip(
        "05_C_side",
        5,
        "Driver C, side tracking: slides past the 0.70 m limit.",
        "rare: see 05_C_chase",
        true,
        S,
        DriverDef::C1,
        T::Trigger(-4.0),
        T::Trigger(4.0),
        Some(Slow { before: 0.8, after: 2.4, scale: 0.3, ramp: 0.6 }),
        SIDE,
        false,
    ),
    clip(
        "05_C_overhead",
        5,
        "Driver C seen from above with the 0.70 m line.",
        "rare: see 05_C_chase",
        true,
        S,
        DriverDef::C1,
        WHOLE.0,
        WHOLE.1,
        None,
        OVER_WIDE,
        true,
    ),
    // 06 feels the floor.
    clip(
        "06_D_chase",
        6,
        "Driver D1 (grip sensor): fast on the dry floor, slows on the wet stretch, speeds up again.",
        "typical: D1 has 0.8% incidents on the validation worlds",
        true,
        S,
        DriverDef::D1,
        WHOLE.0,
        WHOLE.1,
        None,
        CHASE,
        true,
    ),
    clip(
        "06_D_front",
        6,
        "Driver D1, low camera ahead of the robot.",
        "typical",
        true,
        S,
        DriverDef::D1,
        WHOLE.0,
        WHOLE.1,
        None,
        FRONT,
        false,
    ),
    clip(
        "06_D_overhead",
        6,
        "Driver D1 seen from above with the 0.70 m line.",
        "typical",
        true,
        S,
        DriverDef::D1,
        WHOLE.0,
        WHOLE.1,
        None,
        OVER_WIDE,
        true,
    ),
    clip(
        "06_D_wheel",
        6,
        "Driver D1, front left wheel, slow motion around the person stepping in.",
        "typical",
        true,
        S,
        DriverDef::D1,
        T::Trigger(-1.6),
        T::Trigger(2.4),
        Some(SLOW_WHEEL),
        WHEEL,
        false,
    ),
    // 07 knows everything.
    clip(
        "07_F_chase",
        7,
        "Driver F1 (given the true grip ahead): slows before the wet stretch.",
        "typical (not possible on a real robot)",
        true,
        S,
        DriverDef::F1,
        WHOLE.0,
        WHOLE.1,
        None,
        CHASE,
        true,
    ),
    clip(
        "07_F_overhead",
        7,
        "Driver F1 seen from above with the 0.70 m line.",
        "typical (not possible on a real robot)",
        true,
        S,
        DriverDef::F1,
        WHOLE.0,
        WHOLE.1,
        None,
        OVER_WIDE,
        true,
    ),
    // 08 race: same camera for every driver, for a split screen.
    clip(
        "08_race_A_overhead",
        8,
        "Race, driver A, fixed overhead camera.",
        "see 04",
        true,
        S,
        DriverDef::A,
        T::Abs(0.0),
        T::Abs(24.0),
        None,
        OVER_WIDE,
        false,
    ),
    clip(
        "08_race_C_overhead",
        8,
        "Race, driver C, fixed overhead camera.",
        "rare outcome, see 05",
        true,
        S,
        DriverDef::C1,
        T::Abs(0.0),
        T::Abs(24.0),
        None,
        OVER_WIDE,
        false,
    ),
    clip(
        "08_race_D_overhead",
        8,
        "Race, driver D1, fixed overhead camera.",
        "typical, see 06",
        true,
        S,
        DriverDef::D1,
        T::Abs(0.0),
        T::Abs(24.0),
        None,
        OVER_WIDE,
        false,
    ),
    clip(
        "08_race_F_overhead",
        8,
        "Race, driver F1, fixed overhead camera.",
        "typical, see 07",
        true,
        S,
        DriverDef::F1,
        T::Abs(0.0),
        T::Abs(24.0),
        None,
        OVER_WIDE,
        false,
    ),
    clip(
        "08_race_A_side",
        8,
        "Race, driver A, fixed side camera on the wet stretch.",
        "see 04",
        true,
        S,
        DriverDef::A,
        T::Abs(0.0),
        T::Abs(24.0),
        None,
        FIXED_SIDE,
        false,
    ),
    clip(
        "08_race_C_side",
        8,
        "Race, driver C, fixed side camera on the wet stretch.",
        "rare outcome, see 05",
        true,
        S,
        DriverDef::C1,
        T::Abs(0.0),
        T::Abs(24.0),
        None,
        FIXED_SIDE,
        false,
    ),
    clip(
        "08_race_D_side",
        8,
        "Race, driver D1, fixed side camera on the wet stretch.",
        "typical, see 06",
        true,
        S,
        DriverDef::D1,
        T::Abs(0.0),
        T::Abs(24.0),
        None,
        FIXED_SIDE,
        false,
    ),
    clip(
        "08_race_F_side",
        8,
        "Race, driver F1, fixed side camera on the wet stretch.",
        "typical, see 07",
        true,
        S,
        DriverDef::F1,
        T::Abs(0.0),
        T::Abs(24.0),
        None,
        FIXED_SIDE,
        false,
    ),
    // 09 the fleet: twelve robots at work (the viewer's traffic mode).
    Clip {
        fleet: Some((12, 3, 2)),
        ..clip(
            "09_fleet_overview",
            9,
            "Twelve robots working in the hall, slow orbit from above the racks.",
            TYPICAL,
            true,
            None,
            DriverDef::Const(0.0),
            T::Abs(2.0),
            T::Abs(26.0),
            None,
            Rig::Orbit {
                anchor: Anchor::Point(0.0, 0.0, 0.5),
                az: (215.0, 300.0),
                radius: (7.5, 6.5),
                height: (9.4, 8.6),
                fov: 52.0,
            },
            false,
        )
    },
    Clip {
        fleet: Some((12, 3, 2)),
        ..clip(
            "09_fleet_chase",
            9,
            "Chase camera behind one robot of the fleet, through the traffic.",
            TYPICAL,
            true,
            None,
            DriverDef::Const(0.0),
            T::Abs(4.0),
            T::Abs(26.0),
            None,
            CHASE,
            false,
        )
    },
    Clip {
        fleet: Some((12, 3, 2)),
        speed: 8.0,
        ..clip(
            "09_fleet_timelapse",
            9,
            "Time lapse from above, 8 times faster than real time: robots crossing the hall.",
            TYPICAL,
            true,
            None,
            DriverDef::Const(0.0),
            T::Abs(2.0),
            T::Abs(100.0),
            None,
            Rig::Overhead { at: Some((0.0, 0.0)), height: 15.0, fov: 62.0 },
            false,
        )
    },
    // 10 learning: the same route with D after 1, 5, 20 and 150 million steps.
    clip(
        "10_learn_1M_overhead",
        10,
        "D seed 1 after 1 million training steps, from above.",
        "typical for this stage of training",
        true,
        S,
        DriverDef::DAt(1),
        T::Abs(0.0),
        T::Abs(26.0),
        None,
        OVER_WIDE,
        false,
    ),
    clip(
        "10_learn_5M_overhead",
        10,
        "D seed 1 after 5 million training steps, from above.",
        "typical for this stage of training",
        true,
        S,
        DriverDef::DAt(5),
        T::Abs(0.0),
        T::Abs(26.0),
        None,
        OVER_WIDE,
        false,
    ),
    clip(
        "10_learn_20M_overhead",
        10,
        "D seed 1 after 20 million training steps, from above.",
        "typical for this stage of training",
        true,
        S,
        DriverDef::DAt(20),
        T::Abs(0.0),
        T::Abs(26.0),
        None,
        OVER_WIDE,
        false,
    ),
    clip(
        "10_learn_150M_overhead",
        10,
        "D1 after 150 million training steps (the final model), from above.",
        "typical",
        true,
        S,
        DriverDef::D1,
        T::Abs(0.0),
        T::Abs(26.0),
        None,
        OVER_WIDE,
        false,
    ),
    clip(
        "10_learn_1M_chase",
        10,
        "D seed 1 after 1 million training steps, chase camera.",
        "typical for this stage of training",
        true,
        S,
        DriverDef::DAt(1),
        WHOLE.0,
        WHOLE.1,
        None,
        CHASE,
        false,
    ),
    clip(
        "10_learn_5M_chase",
        10,
        "D seed 1 after 5 million training steps, chase camera.",
        "typical for this stage of training",
        true,
        S,
        DriverDef::DAt(5),
        WHOLE.0,
        WHOLE.1,
        None,
        CHASE,
        false,
    ),
    clip(
        "10_learn_20M_chase",
        10,
        "D seed 1 after 20 million training steps, chase camera.",
        "typical for this stage of training",
        true,
        S,
        DriverDef::DAt(20),
        WHOLE.0,
        WHOLE.1,
        None,
        CHASE,
        false,
    ),
    clip(
        "10_learn_150M_chase",
        10,
        "D1 after 150 million training steps (the final model), chase camera.",
        "typical",
        true,
        S,
        DriverDef::D1,
        WHOLE.0,
        WHOLE.1,
        None,
        CHASE,
        false,
    ),
    // 11 the first metre.
    clip(
        "11_first_metre_side",
        11,
        "D1 enters the wet stretch at speed and the person steps in just before it: nothing has been felt yet.",
        "rare: protective stops in the first metre of a slippery stretch fail 5.9% for D, elsewhere about 0.02%",
        true,
        F,
        DriverDef::D1,
        T::Trigger(-4.0),
        T::Trigger(4.0),
        Some(Slow { before: 0.8, after: 2.4, scale: 0.3, ramp: 0.6 }),
        SIDE,
        true,
    ),
    clip(
        "11_first_metre_overhead",
        11,
        "The first metre, from above with the 0.70 m line.",
        "rare, see 11_first_metre_side",
        true,
        F,
        DriverDef::D1,
        T::Trigger(-4.0),
        T::Trigger(4.0),
        Some(Slow { before: 0.8, after: 2.4, scale: 0.3, ramp: 0.6 }),
        OVER,
        true,
    ),
    // 12 the shared map: one robot (the scout) meets the person on the fresh mop and feels it; a second
    // robot (the newcomer), that has not been there, starts later on the same route.
    pair_clip(
        "12_shared_chase",
        "Driver E with robots sharing a map: the scout meets the person in the wet stretch, slides and feels it; its report fills the map; the newcomer, behind it, slows before the stretch. Chase camera on the newcomer, the shared map on the floor (blue dry, amber slippery, clear unknown).",
        DriverDef::EShared,
        CHASE,
        true,
        true,
    ),
    pair_clip(
        "12_shared_overhead",
        "The same run from above, the map on the floor: it fills in where the scout slid, and the newcomer slows before that place.",
        DriverDef::EShared,
        OVER_WIDE,
        true,
        true,
    ),
    pair_clip(
        "12_shared_side",
        "The same run from the side, fixed camera on the stretch.",
        DriverDef::EShared,
        WIDE_SIDE,
        false,
        true,
    ),
    pair_clip(
        "12_split_E_overhead",
        "Split screen, right half: E (reports shared in groups of two), same stage, floor and seed. The newcomer slows before the stretch.",
        DriverDef::EShared,
        OVER_WIDE,
        true,
        true,
    ),
    pair_clip(
        "12_split_Eown_overhead",
        "Split screen, middle: the same policy at the same caution with a group of one (E-own): nothing arrives from the scout and the newcomer enters at full speed.",
        DriverDef::EOwn,
        OVER_WIDE,
        false,
        true,
    ),
    pair_clip(
        "12_split_D_overhead",
        "Split screen, left half: D (grip sensor, no map), same stage, floor and seed. The newcomer enters at speed and slows only once it feels the floor.",
        DriverDef::D1,
        OVER_WIDE,
        true,
        false,
    ),
    pair_clip(
        "12_split_E_side",
        "As 12_split_E_overhead, fixed side camera.",
        DriverDef::EShared,
        WIDE_SIDE,
        false,
        true,
    ),
    pair_clip(
        "12_split_Eown_side",
        "As 12_split_Eown_overhead, fixed side camera.",
        DriverDef::EOwn,
        WIDE_SIDE,
        false,
        true,
    ),
    pair_clip(
        "12_split_D_side",
        "As 12_split_D_overhead, fixed side camera.",
        DriverDef::D1,
        WIDE_SIDE,
        false,
        false,
    ),
];

/// How the example of shot 12 was picked (also in `media/README.md`).
const SELECTION_12: &str = "Illustration, not a statistic. The world seed was picked from the 40 validation world seeds (Split::Test indices 0 to 39, none of the test worlds) as the one where the newcomer of E-own entered the stretch fastest compared with the newcomer of E (0.40 m/s; over the 40 seeds: smallest 0.24, median 0.30, largest 0.40; nobody had an incident in any of them). Mop age 160 s and the scout's stop 0.8 m into the stretch were chosen by me, after a fresh mop (age 0) made E fail its stop in every seed.";

/// A clip of shot 12: the stage with two robots.
const fn pair_clip(
    name: &'static str,
    what: &'static str,
    driver: DriverDef,
    rig: Rig,
    panels: bool,
    map: bool,
) -> Clip {
    Clip {
        pair: Some(6.0),
        seed_idx: 9,
        age: 160.0,
        follow: true,
        map,
        selection: SELECTION_12,
        limit: false,
        ..clip(
            name,
            12,
            what,
            "illustration of the mechanism on one stage and seed, not a statistic; sharing helps by 0.041 m/s at equal 1% incidents in the test (docs/results/phase5/RESULTS.md); it does not make the first metre safer",
            true,
            Some(0.8),
            driver,
            if matches!(rig, Rig::Dolly { .. }) { T::Abs(4.0) } else { T::Abs(2.0) },
            T::Abs(25.0),
            None,
            rig,
            panels,
        )
    }
}

/// Fixed wide view of the whole stretch and its approach from the side of the aisle (shot 12).
const WIDE_SIDE: Rig = Rig::Dolly {
    from: Vec3::new(1.6, 1.8, -1.85),
    to: Vec3::new(1.6, 1.8, -1.85),
    look_from: Vec3::new(1.4, 0.2, 0.5),
    look_to: Vec3::new(1.4, 0.2, 0.5),
    fov: 82.0,
};

const FIXED_SIDE: Rig = Rig::Dolly {
    from: Vec3::new(1.6, 1.15, -1.9),
    to: Vec3::new(1.6, 1.15, -1.9),
    look_from: Vec3::new(1.6, 0.45, 0.5),
    look_to: Vec3::new(1.6, 0.45, 0.5),
    fov: 58.0,
};

pub fn find(name: &str) -> Option<&'static Clip> {
    CLIPS.iter().find(|c| c.name == name)
}

pub fn models_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}
