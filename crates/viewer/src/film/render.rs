//! Offline rendering: the frames of a clip, one by one, to `ffmpeg`.
//!
//! Time is manual. Every update of the app advances the simulation by exactly the time of one
//! frame (or not at all while the encoder is behind), whatever the real time a frame takes, so
//! the motion is smooth and frame N always shows the same thing. The scene is drawn into an
//! image (no window is made), read back and piped to `ffmpeg`. Nothing is drawn into the clip
//! before the assets are loaded and the pipelines have had time to compile.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::time::{Duration, Instant};

use bevy::{
    app::ScheduleRunnerPlugin,
    asset::AssetPlugin,
    camera::{RenderTarget, visibility::RenderLayers},
    prelude::*,
    render::{
        render_resource::{TextureFormat, TextureUsages},
        view::screenshot::{Screenshot, ScreenshotCaptured, save_to_disk},
    },
    time::TimeUpdateStrategy,
    window::{ExitCondition, WindowResolution},
    winit::WinitPlugin,
};
use gripmap_sim::CONTROL_STEP;

use super::camera::{self, Pose};
use super::person::{self, PersonPlan};
use super::shots::{Built, Clip};
use crate::layout::Layout;
use crate::look::{LookPlugin, MainCamera, Quality};
use crate::sim::{Loading, Ready};

pub const FPS: u32 = 60;
/// The picture is drawn this many times larger in each direction and scaled down with a good filter.
pub const SUPERSAMPLE: f32 = 1.5;
/// Stops brighter than the normal viewer, and the cap on the sky's brightest lamps.
const EV_BRIGHTER: f32 = -0.7;
const SKY_CLAMP: f32 = 8.0;

#[derive(Resource, Clone)]
pub struct FilmConfig {
    pub out: PathBuf,
    pub name: String,
    pub panels: bool,
    pub size: (u32, u32),
    /// Draw the 0.70 m line (the overhead version).
    pub limit_line: bool,
    /// Render only the first `n` frames.
    pub max_frames: Option<u32>,
    /// Write these frames as png files into `out/stills` and do not encode.
    pub stills: Option<Vec<u32>>,
    /// Drawn this many times larger in each direction (default `SUPERSAMPLE`).
    pub ss: f32,
    /// The shared map is drawn on the floor.
    pub map_layer: bool,
    /// A soft extra key light over the robot's start (the hero shots).
    pub key: Option<(f32, f32)>,
}

impl FilmConfig {
    /// Size of the picture as drawn, before it is scaled down.
    pub fn drawn_size(&self) -> (u32, u32) {
        (
            (self.size.0 as f32 * self.ss).round() as u32,
            (self.size.1 as f32 * self.ss).round() as u32,
        )
    }
}

/// Simulated and video time of the frame being built.
#[derive(Resource, Default, Clone, Copy)]
pub struct FilmClock {
    pub sim_t: f32,
    pub video_t: f32,
    /// Distance covered since the protective stop was triggered, m.
    pub stopping: f32,
}

/// Everything the frames are made from.
#[derive(Resource)]
struct FilmPlan {
    built: Built,
}

#[derive(Resource)]
struct FilmState {
    target: Handle<Image>,
    /// Frame being built, and how many are asked for and how many have arrived.
    frame: u32,
    asked: u32,
    arrived: u32,
    /// When the scene became ready (None while warming up).
    ready_at: Option<Instant>,
    loaded_at: Option<Instant>,
    frames_since_loaded: u32,
    writer: Option<SyncSender<(u32, Vec<u8>)>>,
    done: std::sync::Arc<std::sync::atomic::AtomicU32>,
    child: Option<std::process::Child>,
    thread: Option<std::thread::JoinHandle<()>>,
    rows: Vec<String>,
    started: Instant,
    last_report: Instant,
}

/// Frames that may be in flight between the render thread and the encoder.
type FrameSender = SyncSender<(u32, Vec<u8>)>;

const IN_FLIGHT: u32 = 16;
const WARM_FRAMES: u32 = 90;
const WARM_SECONDS: f32 = 12.0;

pub fn run(clip: &'static Clip, mut cfg: FilmConfig, models: PathBuf) -> Result<(), String> {
    let _ = crate::textures::FILM_SKY_CLAMP.set(SKY_CLAMP);
    crate::look::EV_OFFSET.store(EV_BRIGHTER.to_bits(), std::sync::atomic::Ordering::Relaxed);
    let mut layout = Layout::hall();
    layout.sign = (-0.7, -1.9, 0.5);
    let built = clip.build(&layout, &models)?;
    if cfg.stills.as_ref().is_some_and(|s| s.is_empty()) {
        let n = built.frames;
        cfg.stills = Some(vec![0, n / 3, 2 * n / 3, n - 1]);
    }
    let frames = cfg.max_frames.map_or(built.frames, |m| m.min(built.frames));
    eprintln!(
        "{}: {} frames ({:.1} s), simulated {:.1} s to {:.1} s",
        cfg.name,
        frames,
        frames as f32 / FPS as f32,
        built.sim_t[0],
        built.sim_t[built.frames as usize - 1]
    );
    // Camera paths are checked before anything is drawn.
    built.check_cameras(&layout, built.cam_track())?;

    let sim = built.make_sim(&layout, &models)?;
    let person = if clip.person { PersonPlan::from_track(&built.track) } else { None };

    std::fs::create_dir_all(&cfg.out).map_err(|e| e.to_string())?;
    let (w, h) = cfg.drawn_size();
    let scale = 2.0 * cfg.ss;
    let mut app = App::new();
    app.add_plugins(
        DefaultPlugins
            .set(WindowPlugin {
                primary_window: Some(Window {
                    resolution: WindowResolution::new(w, h).with_scale_factor_override(scale),
                    ..default()
                }),
                exit_condition: ExitCondition::DontExit,
                close_when_requested: false,
                ..default()
            })
            .set(AssetPlugin {
                file_path: crate::textures::asset_root().to_string_lossy().into_owned(),
                ..default()
            })
            .disable::<WinitPlugin>(),
    )
    .add_plugins(ScheduleRunnerPlugin::run_loop(Duration::ZERO))
    .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO))
    .insert_resource(ClearColor(if std::env::var("FILMDEBUG").is_ok() {
        Color::srgb(1.0, 0.0, 0.0)
    } else {
        Color::srgb(0.02, 0.02, 0.025)
    }))
    .insert_resource(Time::<Fixed>::from_seconds(CONTROL_STEP as f64))
    .insert_resource(Time::<Virtual>::from_max_delta(Duration::from_secs(2)))
    .insert_resource(crate::floor::ReflectionScale(1.0))
    .insert_resource(sim)
    .insert_resource(layout)
    .insert_resource(cfg.clone())
    .insert_resource(FilmClock::default())
    .insert_resource(FilmPlan { built })
    .insert_resource(crate::sim::Shot { target: None, fps: false, frames: 0, seconds: 0.0 })
    .add_plugins((
        LookPlugin { quality: Quality::High, mode: crate::look::CameraMode::Orbit, film: true },
        crate::environment::EnvironmentPlugin,
        crate::floor::FloorPlugin,
        crate::robot_model::RobotModelPlugin,
        crate::robots::RobotsPlugin,
    ))
    .add_systems(FixedUpdate, crate::sim::simulate.run_if(crate::sim::is_ready))
    .add_systems(Startup, (person::spawn_person, person::spawn_markings, spawn_key))
    .add_systems(PostStartup, setup_target)
    .add_systems(
        Update,
        (
            film_frame
                .before(crate::look::hide_roof)
                .before(crate::floor::update_mirror)
                .before(crate::robots::place_robots),
            super::blob::robot_shadows,
            person::setup_player,
            person::recolour,
            person::animate_person,
            person::show_markings,
        )
            .chain(),
    );
    if let Some(p) = person {
        app.insert_resource(p);
    }
    // The slip ring on the floor is a graphic: never in the film.
    app.insert_resource(crate::robots::HideHalos);
    if cfg.panels {
        app.add_plugins(crate::hud::HudPlugin {
            keys: false,
            interactive: false,
            film: true,
            wide_bar: true,
        });
    }
    app.add_plugins(crate::maplayer::MapLayerPlugin { interactive: false, on: cfg.map_layer });
    app.run();
    Ok(())
}

fn spawn_key(mut commands: Commands, cfg: Res<FilmConfig>) {
    let Some((x, y)) = cfg.key else { return };
    // A wide soft spot from above and a little in front: a product-film key light with a real shadow.
    commands.spawn((
        SpotLight {
            color: Color::srgb(1.0, 0.97, 0.92),
            intensity: 60_000.0,
            range: 12.0,
            radius: 0.5,
            shadow_maps_enabled: true,
            inner_angle: 0.35,
            outer_angle: 0.75,
            ..default()
        },
        Transform::from_translation(camera::bv(x + 1.6, y - 1.3, 3.4))
            .looking_at(camera::bv(x, y, 0.2), Vec3::Y),
    ));
}

fn setup_target(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    cfg: Res<FilmConfig>,
    camera: Single<Entity, With<MainCamera>>,
) {
    let (w, h) = cfg.drawn_size();
    let mut image = Image::new_target_texture(w, h, TextureFormat::Rgba8UnormSrgb, None);
    image.texture_descriptor.usage |= TextureUsages::COPY_SRC;
    let handle = images.add(image);
    commands.entity(*camera).insert(RenderTarget::Image(bevy::camera::ImageRenderTarget {
        handle: handle.clone(),
        scale_factor: 2.0 * cfg.ss,
    }));
    let now = Instant::now();
    commands.insert_resource(FilmState {
        target: handle,
        frame: 0,
        asked: 0,
        arrived: 0,
        ready_at: None,
        loaded_at: None,
        frames_since_loaded: 0,
        writer: None,
        done: Default::default(),
        child: None,
        thread: None,
        rows: Vec::new(),
        started: now,
        last_report: now,
    });
}

fn start_encoder(cfg: &FilmConfig, state: &mut FilmState) {
    if cfg.stills.is_some() {
        return;
    }
    let (w, h) = cfg.drawn_size();
    let path = cfg.out.join(format!("{}.mp4", cfg.name));
    let mut child = Command::new("ffmpeg")
        .args(["-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s"])
        .arg(format!("{w}x{h}"))
        .args(["-framerate", &FPS.to_string(), "-i", "-"])
        .args([
            "-vf",
            &format!("scale={}:{}:flags=lanczos+accurate_rnd+full_chroma_int:out_color_matrix=bt709:out_range=tv,format=yuv420p", cfg.size.0, cfg.size.1),
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "14",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
        ])
        .arg(&path)
        .stdin(Stdio::piped())
        .spawn()
        .expect("ffmpeg must be installed");
    let mut stdin = child.stdin.take().expect("ffmpeg stdin");
    let (tx, rx): (FrameSender, Receiver<(u32, Vec<u8>)>) = sync_channel(2);
    let done = state.done.clone();
    let thread = std::thread::spawn(move || {
        let mut next = 0u32;
        let mut held: BTreeMap<u32, Vec<u8>> = BTreeMap::new();
        for (i, data) in rx {
            held.insert(i, data);
            while let Some(d) = held.remove(&next) {
                if stdin.write_all(&d).is_err() {
                    eprintln!("ffmpeg stopped reading");
                    return;
                }
                next += 1;
                done.store(next, std::sync::atomic::Ordering::SeqCst);
            }
        }
    });
    state.child = Some(child);
    state.writer = Some(tx);
    state.thread = Some(thread);
}

#[allow(clippy::too_many_arguments)]
fn film_frame(
    mut commands: Commands,
    cfg: Res<FilmConfig>,
    plan: Res<FilmPlan>,
    mut state: ResMut<FilmState>,
    mut clock: ResMut<FilmClock>,
    layout: Res<Layout>,
    loading: Res<Loading>,
    assets: Res<AssetServer>,
    mut ready: ResMut<Ready>,
    mut virtual_time: ResMut<Time<Virtual>>,
    mut strategy: ResMut<TimeUpdateStrategy>,
    mut exit: MessageWriter<AppExit>,
    mut camera: Single<
        (&mut Transform, &mut GlobalTransform, &mut Projection, &mut RenderLayers),
        With<MainCamera>,
    >,
    mut bodies: Query<(&crate::robots::Body, &mut Visibility)>,
    cams: Query<(&Camera, &RenderTarget), With<MainCamera>>,
) {
    if std::env::var("FILMDEBUG").is_ok() {
        for (c, t) in &cams {
            eprintln!(
                "cam active {} size {:?} target {:?}",
                c.is_active,
                c.physical_target_size(),
                t
            );
        }
    }
    let built = &plan.built;
    let total = cfg.max_frames.map_or(built.frames, |m| m.min(built.frames));
    // Camera for the frame being built (also during warm-up, so that the right things load).
    let f = state.frame.min(built.frames - 1);
    let sim_t = built.sim_t[f as usize];
    *clock =
        FilmClock { sim_t, video_t: f as f32 / FPS as f32, stopping: built.track.stopping(sim_t) };
    let pose = built.camera_pose(f, built.cam_track(), &layout);
    apply_pose(&pose, &mut camera);
    let hide = built.robot_hidden;
    for (_, mut v) in &mut bodies {
        *v = if hide { Visibility::Hidden } else { Visibility::Inherited };
    }

    // Warm-up: wait for assets, then for pipelines to compile and the scene to settle.
    if state.ready_at.is_none() {
        let loaded = loading.0.iter().all(|h| assets.is_loaded_with_dependencies(h.id()));
        if loaded && state.loaded_at.is_none() {
            state.loaded_at = Some(Instant::now());
        }
        if state.loaded_at.is_some() {
            state.frames_since_loaded += 1;
        }
        let waited = state.loaded_at.map_or(0.0, |t| t.elapsed().as_secs_f32());
        if state.frames_since_loaded >= WARM_FRAMES && waited >= WARM_SECONDS {
            ready.0 = true;
            virtual_time.unpause();
            state.ready_at = Some(Instant::now());
            start_encoder(&cfg, &mut state);
            eprintln!(
                "{}: warmed up after {:.1} s, rendering",
                cfg.name,
                state.started.elapsed().as_secs_f32()
            );
        }
        *strategy = TimeUpdateStrategy::ManualDuration(Duration::ZERO);
        return;
    }

    // Frames whose data arrived (or were written) so far.
    let written = if cfg.stills.is_some() {
        state.arrived
    } else {
        state.done.load(std::sync::atomic::Ordering::SeqCst)
    };
    if state.frame >= total {
        // Everything asked for: wait for the last frames, then finish.
        *strategy = TimeUpdateStrategy::ManualDuration(Duration::ZERO);
        if written >= total {
            finish(&cfg, &plan, &mut state);
            exit.write(AppExit::Success);
        }
        return;
    }
    let in_flight = state.asked - state.arrived.min(state.asked);
    if in_flight >= IN_FLIGHT {
        // The encoder is behind: draw the same picture again without advancing time.
        *strategy = TimeUpdateStrategy::ManualDuration(Duration::ZERO);
        return;
    }
    // Ask for this frame.
    let want = cfg.stills.as_ref().is_none_or(|s| s.contains(&f));
    state.rows.push(telemetry_row(f, &clock, &pose, &plan, &cfg));
    if want {
        let frame = f;
        let name = cfg.name.clone();
        let out = cfg.out.clone();
        let stills = cfg.stills.is_some();
        let mut e =
            commands.spawn(Screenshot(RenderTarget::Image(bevy::camera::ImageRenderTarget {
                handle: state.target.clone(),
                scale_factor: 2.0 * cfg.ss,
            })));
        if stills {
            let path = out.join("stills").join(format!("{name}_{frame:05}.png"));
            std::fs::create_dir_all(path.parent().unwrap()).ok();
            e.observe(save_to_disk(path));
            e.observe(move |_: On<ScreenshotCaptured>, mut st: ResMut<FilmState>| st.arrived += 1);
        } else {
            e.observe(move |cap: On<ScreenshotCaptured>, mut st: ResMut<FilmState>| {
                st.arrived += 1;
                let data = cap.image.data.clone().unwrap_or_default();
                if let Some(tx) = &st.writer {
                    let _ = tx.send((frame, data));
                }
            });
        }
        state.asked += 1;
    } else {
        state.asked += 1;
        state.arrived += 1;
    }
    state.frame += 1;
    // Time for the next update: from this frame's simulated time to the next one's.
    let next = (state.frame).min(built.frames - 1) as usize;
    let delta = if state.frame < built.frames {
        (built.sim_t[next] - built.sim_t[f as usize]).max(0.0)
    } else {
        0.0
    };
    *strategy = TimeUpdateStrategy::ManualDuration(Duration::from_secs_f64(delta as f64));
    if state.last_report.elapsed().as_secs_f32() > 10.0 {
        state.last_report = Instant::now();
        let secs = state.ready_at.map_or(1.0, |t| t.elapsed().as_secs_f32().max(1e-3));
        eprintln!(
            "{}: frame {}/{} ({:.1} fps)",
            cfg.name,
            state.frame,
            total,
            state.frame as f32 / secs
        );
    }
}

fn apply_pose(
    pose: &Pose,
    camera: &mut (Mut<Transform>, Mut<GlobalTransform>, Mut<Projection>, Mut<RenderLayers>),
) {
    let t = Transform::from_translation(pose.pos).looking_at(pose.look, pose.up);
    *camera.0 = t;
    *camera.1 = GlobalTransform::from(t);
    *camera.2 = Projection::Perspective(PerspectiveProjection {
        fov: pose.fov.to_radians(),
        near: 0.08,
        far: 120.0,
        ..default()
    });
    // As in the normal viewer: the roof is left out when the camera is above it.
    let wanted = if pose.pos.y > 4.7 {
        RenderLayers::from_layers(&[0, 1, 2])
    } else {
        RenderLayers::from_layers(&[0, 1, 2, crate::environment::ROOF_LAYER])
    };
    if *camera.3 != wanted {
        *camera.3 = wanted;
    }
}

/// Pixel position of a point (Bevy axes) seen by `pose`, for a picture of `size`.
fn project(pose: &Pose, size: (u32, u32), p: Vec3) -> [f32; 2] {
    let view = Transform::from_translation(pose.pos).looking_at(pose.look, pose.up);
    let local = view.compute_affine().inverse().transform_point3(p);
    let aspect = size.0 as f32 / size.1 as f32;
    let t = (pose.fov.to_radians() / 2.0).tan();
    let (x, y, z) = (local.x, local.y, -local.z);
    if z <= 0.01 {
        return [f32::NAN, f32::NAN];
    }
    let ndc = (x / (z * t * aspect), y / (z * t));
    [(ndc.0 * 0.5 + 0.5) * size.0 as f32, (0.5 - ndc.1 * 0.5) * size.1 as f32]
}

fn num(v: f32) -> String {
    if v.is_finite() { format!("{v:.4}") } else { "null".into() }
}

fn pair(p: [f32; 2]) -> String {
    format!("[{},{}]", num(p[0]), num(p[1]))
}

/// One line of the telemetry file: what the picture of this frame shows, with the pixel
/// positions of the things that labels may need to follow.
fn telemetry_row(
    frame: u32,
    clock: &FilmClock,
    pose: &Pose,
    plan: &FilmPlan,
    cfg: &FilmConfig,
) -> String {
    use super::person::{AHEAD, LIMIT};
    // The state drawn: between the last two control steps. Use the track for the motion
    // values at the displayed time (they are the same numbers, and not delayed).
    let s = plan.built.cam_track().at(clock.sim_t);
    let scout = plan.built.view.as_ref().map(|_| plan.built.track.at(clock.sim_t));
    let size = cfg.size;
    let robot_bv = camera::bv(s.x, s.y, 0.0);
    let (sn, cs) = s.yaw.sin_cos();
    let wheels: Vec<String> = (0..4)
        .map(|k| {
            let (wx, wy) =
                (if k < 2 { 0.27 } else { -0.27 }, if k % 2 == 0 { 0.25 } else { -0.25 });
            let q = camera::bv(s.x + cs * wx - sn * wy, s.y + sn * wx + cs * wy, 0.0);
            pair(project(pose, size, q))
        })
        .collect();
    let eps = Vec3::Y * 0.0;
    let view = Transform::from_translation(pose.pos).looking_at(pose.look, pose.up);
    let stop_state = match s.stop {
        1 => "braking",
        2 => "held",
        _ => "none",
    };
    let person = PersonPlan::from_track(&plan.built.track).map(|p| {
        let pos = p.state(clock.sim_t).pos;
        let head = camera::bv(pos.0, pos.1, 1.7);
        let foot = camera::bv(pos.0, pos.1, 0.0);
        let lim = p.limit_point();
        let n = (-p.dir.1, p.dir.0);
        let a = camera::bv(lim.0 - n.0 * 0.45, lim.1 - n.1 * 0.45, 0.0);
        let b = camera::bv(lim.0 + n.0 * 0.45, lim.1 + n.1 * 0.45, 0.0);
        format!(
            "{{\"x\":{},\"y\":{},\"head_px\":{},\"foot_px\":{},\"stands_at\":[{},{}],\"ahead_of_trigger_m\":{AHEAD},\"limit_m\":{LIMIT},\"limit_line_px\":[{},{}],\"limit_line_drawn\":{}}}",
            num(pos.0),
            num(pos.1),
            pair(project(pose, size, head)),
            pair(project(pose, size, foot)),
            num(p.stand().0),
            num(p.stand().1),
            pair(project(pose, size, a)),
            pair(project(pose, size, b)),
            cfg.limit_line && clock.sim_t >= p.trigger_t - 0.4
        )
    });
    let m = view.compute_affine().inverse();
    let cols = m.to_cols_array_2d();
    let _ = (cols, eps);
    format!(
        "{{\"frame\":{frame},\"t_video\":{:.5},\"t_sim\":{:.5},\"camera\":{{\"pos\":[{},{},{}],\"look\":[{},{},{}],\"fov_y_deg\":{},\"aspect\":{:.5},\"size\":[{},{}]}},\"robot\":{{\"x\":{},\"y\":{},\"yaw\":{},\"speed\":{},\"speed_cmd\":{},\"route_s\":{},\"p_slippery\":{},\"stop\":\"{}\",\"stop_distance\":{},\"stop_limit\":0.7,\"centre_px\":{},\"wheels_px\":[{}]}},\"person\":{},\"map_ahead\":{},\"scout\":{}}}",
        clock.video_t,
        clock.sim_t,
        num(pose.pos.x),
        num(-pose.pos.z),
        num(pose.pos.y),
        num(pose.look.x),
        num(-pose.look.z),
        num(pose.look.y),
        num(pose.fov),
        size.0 as f32 / size.1 as f32,
        size.0,
        size.1,
        num(s.x),
        num(s.y),
        num(s.yaw),
        num(s.v),
        num(s.command.0),
        num(s.s),
        num(s.p_slippery),
        stop_state,
        num(plan.built.track.stopping(clock.sim_t)),
        pair(project(pose, size, robot_bv + Vec3::Y * 0.25)),
        wheels.join(","),
        person.unwrap_or_else(|| "null".into()),
        if s.map_p.is_finite() {
            format!(
                "{{\"p_slippery\":{},\"known\":{},\"metres_ahead\":2.5}}",
                num(s.map_p),
                num(s.map_known)
            )
        } else {
            "null".into()
        },
        scout.map_or("null".into(), |q| format!(
            "{{\"x\":{},\"y\":{},\"speed\":{}}}",
            num(q.x),
            num(q.y),
            num(q.v)
        )),
    )
}

fn finish(cfg: &FilmConfig, plan: &FilmPlan, state: &mut FilmState) {
    state.writer = None;
    if let Some(t) = state.thread.take() {
        let _ = t.join();
    }
    if let Some(mut c) = state.child.take() {
        let _ = c.wait();
    }
    if cfg.stills.is_none() {
        let path = cfg.out.join(format!("{}.json", cfg.name));
        let mut text = String::from("{\n");
        text.push_str(&format!(
            "\"clip\":\"{}\",\"fps\":{FPS},\"frames\":{},\n",
            cfg.name,
            state.rows.len()
        ));
        text.push_str(&plan.built.summary(&plan.built.track));
        text.push_str(",\n\"per_frame\":[\n");
        text.push_str(&state.rows.join(",\n"));
        text.push_str("\n]}\n");
        std::fs::write(&path, text).expect("write telemetry");
    }
    eprintln!(
        "{}: {} frames in {:.0} s",
        cfg.name,
        state.rows.len(),
        state.started.elapsed().as_secs_f32()
    );
}
