//! What the overlay shows, taken from the simulation ten times a second, and how each
//! readout turns into text, bar fill and visibility.

use std::collections::VecDeque;

use bevy::{
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    ecs::system::SystemParam,
    prelude::*,
    window::PrimaryWindow,
};
use gripmap_sim::{floor::Surface, world::Other};

use super::kit::*;
use crate::layout::Layout;
use crate::look::{CameraMode, Quality};
use crate::sim::{FleetCounts, HIT_ALERT_SECONDS, SKID, Sim, tyre_name};

pub const WHEELS: [&str; 4] = ["FL", "FR", "RL", "RR"];
/// Samples of history: 10 s at ten per second.
pub const SAMPLES: usize = 100;
/// The motor load bar runs to this fraction of the continuous rating.
pub const LOAD_MAX: f32 = 2.5;
/// Slip speed at the top of the history graph, m/s.
pub const SLIP_TOP: f32 = 1.0;

#[derive(Clone, Copy, Default)]
pub struct WheelSnap {
    pub slip: f32,
    /// Tyre force on the robot, body frame (forward, left), N.
    pub force: Vec2,
    pub mu: f32,
    pub surface: &'static str,
    pub wet: bool,
    pub current: f32,
    pub load: f32,
    pub temp: f32,
}

pub struct Alert {
    pub tag: &'static str,
    pub message: String,
    pub color: Color,
}

/// What the sensor or the knowledge of a driver says about the floor (film mode).
#[derive(Clone, Copy, Default, PartialEq)]
pub enum Gauge {
    /// A and C and a fixed speed: nothing.
    #[default]
    CannotTell,
    /// D: the sensor's probability that the floor is slippery.
    Chance(f32),
    /// F: the true grip ahead.
    Knows(bool),
}

/// The film's dashboard: the driver in words, the gauge and the protective stop.
#[derive(Clone, Default)]
pub struct FilmInfo {
    pub driver: String,
    pub gauge: Gauge,
    /// Distance from where the safety system cut in, m, while a stop is active.
    pub stop: Option<f32>,
    /// The shared map's belief 3 m ahead: probability of slippery floor and how much is known.
    pub map_ahead: Option<(f32, f32)>,
}

#[derive(Resource, Default)]
pub struct Snap {
    pub film: Option<FilmInfo>,
    pub fleet: bool,
    /// "FR-1" or "FR-1 no. 17".
    pub name: String,
    /// The selected robot is driven by the keys.
    pub manual: bool,
    pub robots: usize,
    /// Distance of the selected robot to its goal, m, and what it is doing about it.
    pub goal: f32,
    pub note: String,
    pub counts: FleetCounts,
    pub demo: bool,
    pub time: f32,
    pub fps: f32,
    pub camera: &'static str,
    pub quality: &'static str,
    pub tyre: String,
    pub command: (f32, f32),
    pub speed: f32,
    pub sideways: f32,
    pub yaw_rate: f32,
    pub gap: f32,
    pub slip_max: f32,
    pub load_max: f32,
    pub wheels: [WheelSnap; 4],
    pub charge: f32,
    pub volt: f32,
    pub amp: f32,
    pub alerts: Vec<Alert>,
    /// Window size in logical pixels, and device pixels per logical pixel.
    pub window: Vec2,
    pub scale: f32,
    pub keys: bool,
    /// Bumped on every refresh; plots redraw when it changes.
    pub serial: u32,
}

#[derive(Resource, Default)]
pub struct History {
    pub slip: VecDeque<f32>,
    pub load: VecDeque<f32>,
    last_time: f32,
}

#[derive(SystemParam)]
pub struct Inputs<'w, 's> {
    pub sim: Res<'w, Sim>,
    pub layout: Res<'w, Layout>,
    pub camera: Res<'w, CameraMode>,
    pub quality: Res<'w, Quality>,
    pub diagnostics: Res<'w, DiagnosticsStore>,
    pub window: Single<'w, 's, &'static Window, With<PrimaryWindow>>,
    /// Only while filming: the stopping distance comes from the same track as the telemetry.
    pub film_clock: Option<Res<'w, crate::film::render::FilmClock>>,
}

/// Take a new snapshot, at most ten times a second.
pub fn refresh(
    inputs: Inputs,
    real: Res<Time<Real>>,
    mut since: Local<f32>,
    mut snap: ResMut<Snap>,
    mut history: ResMut<History>,
) {
    *since += real.delta_secs();
    let window = Vec2::new(inputs.window.width(), inputs.window.height());
    let resized = window != snap.window || inputs.window.scale_factor() != snap.scale;
    if *since < 0.1 && snap.serial != 0 && !resized {
        return;
    }
    *since = 0.0;
    let sim = &*inputs.sim;
    let robot = sim.robot();
    let (vx, vy) = robot.velocity();

    let mut wheels = [WheelSnap::default(); 4];
    for (i, w) in wheels.iter_mut().enumerate() {
        let telemetry = &robot.wheels[i];
        let (x, y) = robot.wheel_world(i);
        let contact = sim.floor().contact(x, y, sim.floor_time());
        let motor = &robot.motors[i];
        *w = WheelSnap {
            slip: telemetry.slip_speed(),
            force: Vec2::new(telemetry.force.0, telemetry.force.1),
            mu: telemetry.mu,
            surface: match sim.floor().surface(x, y) {
                Surface::Concrete => "Concrete",
                Surface::Tile => "Tile",
                Surface::Polished => "Polished",
                Surface::Carpet => "Carpet",
            },
            wet: contact.wetness > 0.3,
            current: motor.current,
            load: motor.load,
            temp: motor.winding_temp as f32,
        };
    }
    let slip_max = wheels.iter().map(|w| w.slip).fold(0.0, f32::max);
    let load_max = wheels.iter().map(|w| w.load).fold(0.0, f32::max);

    snap.film = sim.film.as_ref().map(|feed| {
        let (driver, gauge) = match feed.run.tag {
            'A' => ("A  Rules, does not know the floor", Gauge::CannotTell),
            'C' => ("C  Learned, does not know the floor", Gauge::CannotTell),
            'D' => (
                "D  Learned, feels the floor",
                Gauge::Chance(feed.p_slips.get(sim.selected).copied().flatten().unwrap_or(0.0)),
            ),
            'E' | 'O' => (
                if feed.run.tag == 'E' {
                    "E  Learned, feels the floor, reads the shared map"
                } else {
                    "E-own  Learned, feels the floor, reads only its own map"
                },
                Gauge::Chance(feed.p_slips.get(sim.selected).copied().flatten().unwrap_or(0.0)),
            ),
            'F' => {
                let env = &feed.run.env;
                let view = env.view(0);
                let oracle = env.oracle(0);
                let n = view.route.p.len();
                let slick = (view.at..(view.at + 25).min(n))
                    .any(|i| oracle.route_grip(view.route, i) < gripmap_task::SLICK_GRIP);
                ("F  Learned, knows the floor ahead", Gauge::Knows(slick))
            }
            _ => ("Fixed speed, does not know the floor", Gauge::CannotTell),
        };
        let ahead = feed.run.map_belief(
            sim.selected,
            robot.x + 3.0 * robot.yaw.cos(),
            robot.y + 3.0 * robot.yaw.sin(),
        );
        let stop = feed
            .infos
            .get(sim.selected)
            .filter(|i| i.stop != 0)
            .map(|_| inputs.film_clock.as_ref().map_or(0.0, |c| c.stopping));
        FilmInfo { driver: driver.into(), gauge, stop, map_ahead: ahead }
    });
    snap.fleet = sim.is_fleet();
    snap.name = if snap.fleet { sim.name(sim.selected) } else { "FR-1".into() };
    snap.manual = sim.manual();
    snap.robots = sim.robot_count();
    snap.goal = sim.distance_to_goal().unwrap_or(0.0);
    snap.note = goal_note(sim);
    snap.counts = sim.counts();
    snap.demo = sim.demo;
    snap.time = sim.time;
    snap.fps = inputs
        .diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FPS)
        .and_then(|d| d.smoothed())
        .unwrap_or(0.0) as f32;
    snap.camera = inputs.camera.name();
    snap.quality = inputs.quality.name();
    snap.tyre =
        format!("{}, {:.0} kg", tyre_name(robot.params.tyre.kind), robot.params.payload.mass);
    // On the film's stage the driver gives the commands, not the keys or the demo script.
    let command = match &sim.film {
        Some(feed) => feed.infos.get(sim.selected).map(|i| i.command).unwrap_or_default(),
        None => sim.command,
    };
    snap.command = (command.linear, command.angular);
    snap.speed = vx;
    snap.sideways = vy;
    snap.yaw_rate = robot.yaw_rate;
    snap.gap = sim.ghost_gap();
    snap.slip_max = slip_max;
    snap.load_max = load_max;
    snap.wheels = wheels;
    snap.charge = robot.battery.soc as f32;
    snap.volt = robot.battery.voltage;
    snap.amp = robot.battery.current;
    snap.window = window;
    snap.scale = inputs.window.scale_factor();
    snap.serial = snap.serial.wrapping_add(1);

    // Alerts, highest priority first, at most two.
    let mut alerts = Vec::new();
    if robot.battery.cut_off {
        alerts.push(Alert { tag: "BATTERY", message: "cut-off, power removed".into(), color: BAD });
    }
    if let Some(hit) = &sim.hits[sim.selected]
        && sim.time - hit.time < HIT_ALERT_SECONDS
    {
        let with = match hit.other {
            Other::Robot(j) => sim.name(j),
            Other::Solid(k) => format!("a {}", inputs.layout.solids[k].name),
            Other::Wall(_) => "the hall wall".to_string(),
        };
        alerts.push(Alert {
            tag: "COLLISION",
            message: format!("hit {with}, peak {:.0} N", hit.peak),
            color: BAD,
        });
    }
    let hottest = robot.motors.iter().map(|m| m.winding_temp as f32).fold(0.0, f32::max);
    let params = &robot.params;
    let limit = params.driver.limit(&params.motor, hottest);
    if limit < params.driver.current_limit - 0.05 {
        alerts.push(Alert {
            tag: "POWER LIMIT",
            message: format!(
                "driver cuts current to {limit:.1} A of {:.0} A",
                params.driver.current_limit
            ),
            color: BAD,
        });
    }
    if load_max > 1.0 {
        let at = wheels.iter().position(|w| w.load == load_max).unwrap_or(0);
        alerts.push(Alert {
            tag: "OVERLOAD",
            message: format!("motor {} at {:.0}% of rating", WHEELS[at], 100.0 * load_max),
            color: BAD,
        });
    }
    if slip_max > SKID {
        alerts.push(Alert {
            tag: "SLIDING",
            message: format!("tyres slip at {slip_max:.2} m/s"),
            color: WARN,
        });
    }
    alerts.truncate(2);
    snap.alerts = alerts;

    if sim.time < history.last_time {
        history.slip.clear();
        history.load.clear();
    }
    history.last_time = sim.time;
    let history = &mut *history;
    for (buffer, v) in [(&mut history.slip, slip_max), (&mut history.load, load_max)] {
        if buffer.len() == SAMPLES {
            buffer.pop_front();
        }
        buffer.push_back(v);
    }
}

/// What the selected robot is doing about its goal, in words.
fn goal_note(sim: &Sim) -> String {
    let Some(traffic) = &sim.traffic else {
        return "gap to the ghost: same commands, dry floor".into();
    };
    let i = sim.selected;
    if sim.manual() {
        "you drive; traffic takes over 3 s after the last key".into()
    } else if let Some(j) = traffic.waiting_for(i) {
        format!("giving way to {}", sim.name(j))
    } else if traffic.dwelling(i) {
        "arrived; this is its next goal".into()
    } else {
        format!("on its way; goals reached so far: {}", traffic.robot_goals(i))
    }
}

/// Which readout a text node shows.
#[derive(Component, Clone, Copy)]
pub enum Field {
    Name,
    /// Headline of the Motion card: the gap to the ghost, or the distance to the goal.
    GapTitle,
    GapNote,
    GapUnit,
    GaugeTitle,
    GaugeValue,
    MapAhead,
    MapTitle,
    FleetSliding,
    FleetSlips,
    FleetOverloaded,
    FleetWaiting,
    FleetContacts,
    FleetLow,
    FleetGoals,
    FleetCount,
    Mode,
    Time,
    Fps,
    Camera,
    Tyre,
    Gap,
    SpeedCmd,
    SpeedAct,
    TurnCmd,
    TurnAct,
    Sideways,
    Current(usize),
    Load(usize),
    Temp(usize),
    Battery,
    Charge,
    Grip(usize),
    Surface(usize),
    SlipNow,
    LoadNow,
    AlertTag(usize),
    AlertMsg(usize),
}

impl Field {
    pub fn text(self, s: &Snap) -> (String, Color) {
        let signed = |v: f32| format!("{v:+.2}");
        match self {
            Field::Name => (s.name.clone(), TEXT),
            Field::GapTitle => (
                match (&s.film, s.fleet) {
                    (Some(f), _) if f.stop.is_some() => "Stopping distance, limit 0.70 m",
                    (Some(_), _) => "Speed",
                    (None, true) => "Distance to the goal",
                    (None, false) => "Pushed off the dry path by",
                }
                .into(),
                TEXT,
            ),
            Field::GapNote => match &s.film {
                Some(f) => (
                    match f.stop {
                        Some(d) if d > 0.70 => "beyond the limit",
                        Some(_) => "within the limit",
                        None => "",
                    }
                    .into(),
                    DIM,
                ),
                None => (s.note.clone(), DIM),
            },
            Field::GapUnit => (
                if s.film.as_ref().is_some_and(|f| f.stop.is_none()) { "m/s" } else { "m" }.into(),
                DIM,
            ),
            Field::GaugeTitle => (
                match s.film.as_ref().map(|f| f.gauge) {
                    Some(Gauge::Knows(_)) => "Knows what the floor ahead is",
                    _ => "Chance that the floor is slippery",
                }
                .into(),
                TEXT,
            ),
            Field::MapAhead => match s.film.as_ref().and_then(|f| f.map_ahead) {
                Some((p, known)) if known > 0.1 => {
                    (format!("Map, 3 m ahead: {:.0}% slippery", 100.0 * p), DIM)
                }
                Some(_) => ("Map, 3 m ahead: nothing known".into(), DIM),
                None => (String::new(), DIM),
            },
            Field::GaugeValue => match s.film.as_ref().map(|f| f.gauge) {
                Some(Gauge::Chance(p)) => {
                    (format!("{:3.0}%", 100.0 * p), if p > 0.5 { WARN } else { TEXT })
                }
                Some(Gauge::Knows(true)) => ("slippery ahead".into(), WARN),
                Some(Gauge::Knows(false)) => ("dry ahead".into(), TEXT),
                _ => ("cannot tell".into(), DIM),
            },
            Field::MapTitle => (
                if s.film.as_ref().is_some_and(|f| f.map_ahead.is_some()) {
                    "Hall, true grip, for comparison".into()
                } else if s.fleet {
                    format!("Hall, grip for the tyres of {}", s.name)
                } else {
                    "Hall, grip colours".into()
                },
                TEXT,
            ),
            Field::FleetSliding => {
                (s.counts.sliding.to_string(), if s.counts.sliding > 0 { WARN } else { TEXT })
            }
            Field::FleetSlips => {
                (s.counts.slips.to_string(), if s.counts.slips > 0 { WARN } else { TEXT })
            }
            Field::FleetOverloaded => {
                (s.counts.overloaded.to_string(), if s.counts.overloaded > 0 { BAD } else { TEXT })
            }
            Field::FleetWaiting => (s.counts.waiting.to_string(), TEXT),
            Field::FleetContacts => {
                (s.counts.contacts.to_string(), if s.counts.contacts > 0 { WARN } else { TEXT })
            }
            Field::FleetLow => (
                s.counts.low_battery.to_string(),
                if s.counts.low_battery > 0 { BAD } else { TEXT },
            ),
            Field::FleetGoals => (s.counts.goals.to_string(), TEXT),
            Field::FleetCount => (format!("{} robots", s.robots), DIM),
            Field::Mode if s.film.is_some() => {
                (s.film.as_ref().map_or(String::new(), |f| f.driver.clone()), ACCENT)
            }
            Field::Camera | Field::Fps if s.film.is_some() => (String::new(), DIM),
            Field::Mode => (
                match (s.fleet, s.manual, s.demo) {
                    (true, true, _) | (false, _, false) => "MANUAL",
                    (true, false, _) => "TRAFFIC",
                    (false, _, true) => "DEMO",
                }
                .into(),
                ACCENT,
            ),
            Field::Time => (format!("t {:6.1} s", s.time), TEXT),
            Field::Fps => (format!("{:3.0} fps", s.fps), DIM),
            Field::Camera => (format!("{} view, {} quality", s.camera, s.quality), DIM),
            Field::Tyre => (s.tyre.clone(), DIM),
            Field::Gap if s.fleet => (format!("{:.1}", s.goal), TEXT),
            Field::Gap if s.film.is_some() => {
                let f = s.film.as_ref();
                match f.and_then(|f| f.stop) {
                    Some(d) => (format!("{d:.2}"), if d > 0.70 { BAD } else { GOOD }),
                    // Standing still must not read "-0.00".
                    None => {
                        (format!("{:.2}", if s.speed.abs() < 0.005 { 0.0 } else { s.speed }), TEXT)
                    }
                }
            }
            Field::Gap => (
                format!("{:.2}", s.gap),
                if s.gap >= 0.5 {
                    BAD
                } else if s.gap >= 0.1 {
                    WARN
                } else {
                    TEXT
                },
            ),
            Field::SpeedCmd => (signed(s.command.0), TEXT),
            Field::SpeedAct => (signed(s.speed), TEXT),
            Field::TurnCmd => (signed(s.command.1), TEXT),
            Field::TurnAct => (signed(s.yaw_rate), TEXT),
            Field::Sideways => {
                (signed(s.sideways), if s.sideways.abs() > 0.1 { WARN } else { TEXT })
            }
            Field::Current(i) => (format!("{:+5.1} A", s.wheels[i].current), TEXT),
            Field::Load(i) => {
                let l = s.wheels[i].load;
                (format!("{:3.0}%", 100.0 * l), if l > 1.0 { BAD } else { TEXT })
            }
            Field::Temp(i) => (format!("{:3.0} °C", s.wheels[i].temp), TEXT),
            Field::Battery => (format!("{:.1} V  {:+.1} A", s.volt, s.amp), TEXT),
            Field::Charge => {
                (format!("{:.0}%", 100.0 * s.charge), if s.charge < 0.15 { BAD } else { TEXT })
            }
            Field::Grip(i) => (format!("{:.2}", s.wheels[i].mu), TEXT),
            Field::Surface(i) => {
                let w = &s.wheels[i];
                (
                    if w.wet { format!("{}, wet", w.surface) } else { w.surface.to_string() },
                    if w.wet { WARN } else { DIM },
                )
            }
            Field::SlipNow => {
                (format!("{:.2} m/s", s.slip_max), if s.slip_max > SKID { WARN } else { TEXT })
            }
            Field::LoadNow => {
                (format!("{:.0}%", 100.0 * s.load_max), if s.load_max > 1.0 { BAD } else { TEXT })
            }
            Field::AlertTag(i) => {
                s.alerts.get(i).map_or((String::new(), TEXT), |a| (a.tag.to_string(), a.color))
            }
            Field::AlertMsg(i) => {
                s.alerts.get(i).map_or((String::new(), TEXT), |a| (a.message.clone(), TEXT))
            }
        }
    }
}

/// Which bar a fill node is. The fill runs from fraction `a` to `b` of the track.
#[derive(Component, Clone, Copy)]
pub enum Bar {
    SpeedCmd,
    SpeedAct,
    TurnCmd,
    TurnAct,
    Sideways,
    Load(usize),
    Charge,
    Grip(usize),
    /// Chance that the floor is slippery (film).
    Gauge,
}

/// Speed and turn rate bars span plus and minus this much.
pub const SPEED_RANGE: f32 = 1.5;
pub const SIDE_RANGE: f32 = 0.5;

impl Bar {
    pub fn fill(self, s: &Snap) -> (f32, f32, Color) {
        let centred = |v: f32, range: f32| (0.5, 0.5 + 0.5 * (v / range).clamp(-1.0, 1.0));
        let from_zero = |v: f32, range: f32| (0.0, (v / range).clamp(0.0, 1.0));
        let dim = Color::srgb(0.55, 0.60, 0.68);
        match self {
            Bar::SpeedCmd => {
                let (a, b) = centred(s.command.0, SPEED_RANGE);
                (a, b, dim)
            }
            Bar::SpeedAct => {
                let (a, b) = centred(s.speed, SPEED_RANGE);
                (a, b, ACCENT)
            }
            Bar::TurnCmd => {
                let (a, b) = centred(s.command.1, SPEED_RANGE);
                (a, b, dim)
            }
            Bar::TurnAct => {
                let (a, b) = centred(s.yaw_rate, SPEED_RANGE);
                (a, b, ACCENT)
            }
            Bar::Sideways => {
                let (a, b) = centred(s.sideways, SIDE_RANGE);
                (a, b, if s.sideways.abs() > 0.1 { WARN } else { ACCENT })
            }
            Bar::Load(i) => {
                let l = s.wheels[i].load;
                let (a, b) = from_zero(l, LOAD_MAX);
                (a, b, if l > 1.0 { BAD } else { ACCENT })
            }
            Bar::Charge => {
                let (a, b) = from_zero(s.charge, 1.0);
                (a, b, if s.charge < 0.15 { BAD } else { GOOD })
            }
            Bar::Gauge => match s.film.as_ref().map(|f| f.gauge) {
                Some(Gauge::Chance(p)) => {
                    (0.0, p.clamp(0.0, 1.0), if p > 0.5 { WARN } else { ACCENT })
                }
                Some(Gauge::Knows(true)) => (0.0, 1.0, WARN),
                Some(Gauge::Knows(false)) => (0.0, 0.0, ACCENT),
                _ => (0.0, 1.0, Color::srgb(0.30, 0.33, 0.38)),
            },
            Bar::Grip(i) => {
                let mu = s.wheels[i].mu;
                let (a, b) = from_zero(mu, 1.0);
                (a, b, if mu < 0.25 { WARN } else { Color::srgb(0.55, 0.78, 0.95) })
            }
        }
    }
}

/// Parts of the overlay that come and go.
#[derive(Component, Clone, Copy)]
pub enum Show {
    Alert(usize),
    /// The Motion and Drivetrain cards.
    Side,
    Floor,
    History,
    Map,
    Keys,
    /// The fleet card.
    Fleet,
    /// Legend of the fleet map.
    FleetLegend,
    /// Ghost legend (single robot).
    Ghost,
    /// The gauge card of the film's dashboard.
    Gauge,
}

/// Below this width (logical pixels) the centre is too narrow for history or keys.
const NARROW: f32 = 1100.0;

/// Size of the map canvas for this window, if it is shown.
pub fn map_size(s: &Snap) -> Option<Vec2> {
    if s.window.y >= 700.0 {
        Some(Vec2::new(320.0, 214.0))
    } else if s.window.y >= 560.0 {
        Some(Vec2::new(240.0, 160.0))
    } else {
        None
    }
}

impl Show {
    pub fn visible(self, s: &Snap) -> bool {
        match self {
            Show::Alert(i) => i < s.alerts.len(),
            // In a narrow window the key list takes the place of the side cards.
            Show::Side => !(s.keys && s.window.x < NARROW),
            Show::Floor => s.window.y >= 560.0 && Show::Side.visible(s),
            Show::History => s.window.x >= NARROW && s.window.y >= 600.0 && !s.keys,
            Show::Map => map_size(s).is_some() && Show::Side.visible(s),
            Show::Keys => s.keys,
            Show::Fleet => s.fleet && s.window.y >= 680.0 && Show::Side.visible(s),
            Show::FleetLegend => s.fleet,
            Show::Ghost => !s.fleet && s.film.is_none(),
            Show::Gauge => s.film.is_some(),
        }
    }
}
