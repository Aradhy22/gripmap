//! Camera, tone mapping, post-processing, quality levels, the four views and start-up readiness.

use std::f32::consts::PI;

use bevy::{
    anti_alias::smaa::{Smaa, SmaaPreset},
    camera::{Exposure, Hdr, visibility::RenderLayers},
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    input::mouse::{AccumulatedMouseMotion, AccumulatedMouseScroll},
    light::{DirectionalLightShadowMap, GeneratedEnvironmentMapLight},
    pbr::{ContactShadows, ScreenSpaceAmbientOcclusion, ScreenSpaceAmbientOcclusionQualityLevel},
    post_process::bloom::Bloom,
    prelude::*,
};

use crate::layout::{HALL, Layout, START};
use crate::robots::Body;
use crate::sim::{Loading, Ready, Sim, on_floor};
use crate::textures;

/// Exposure of the main camera and of the reflection camera, EV at ISO 100.
pub const EV100: f32 = 7.2;
/// Offset to the exposure in stops (film mode brightens a little: negative is brighter).
pub static EV_OFFSET: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

pub fn ev100() -> f32 {
    EV100 + f32::from_bits(EV_OFFSET.load(std::sync::atomic::Ordering::Relaxed))
}
/// Strength of the HDRI light, cd/m2.
pub const SKY_INTENSITY: f32 = 40.0;
/// Frames drawn after everything has loaded, before simulated time starts.
const WARM_UP_FRAMES: u32 = 60;
const WARM_UP_SECONDS: f32 = 6.0;

/// The sky cubemap made from the HDRI.
#[derive(Resource)]
pub struct SkyCube(pub Handle<Image>);

#[derive(Resource, Clone, Copy, PartialEq, Eq, Debug)]
pub enum Quality {
    Low,
    Medium,
    High,
}

impl Quality {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    fn next(self) -> Self {
        match self {
            Self::Low => Self::Medium,
            Self::Medium => Self::High,
            Self::High => Self::Low,
        }
    }

    /// Size of the reflection image relative to the window, 0 for none.
    pub fn reflection_scale(self) -> f32 {
        match self {
            Self::Low => 0.0,
            Self::Medium => 0.4,
            Self::High => 0.6,
        }
    }

    /// Resolution of the main pass relative to the window.
    fn render_scale(self) -> f32 {
        match self {
            Self::Low => 0.6,
            Self::Medium => 1.0,
            Self::High => 1.0,
        }
    }

    fn shadow_size(self) -> usize {
        match self {
            Self::Low => 1024,
            Self::Medium => 1024,
            Self::High => 2048,
        }
    }
}

#[derive(Resource, Clone, Copy, PartialEq, Eq, Debug)]
pub enum CameraMode {
    Chase,
    Orbit,
    Plan,
    Cinematic,
    /// Fleet only: an elevated three-quarter view of the main aisle, above the roof.
    Overview,
}

impl CameraMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "chase" => Some(Self::Chase),
            "orbit" => Some(Self::Orbit),
            "plan" => Some(Self::Plan),
            "cinematic" => Some(Self::Cinematic),
            "overview" => Some(Self::Overview),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Chase => "chase",
            Self::Orbit => "orbit",
            Self::Plan => "plan",
            Self::Cinematic => "cinematic",
            Self::Overview => "overview",
        }
    }

    fn next(self, fleet: bool) -> Self {
        match self {
            Self::Chase => Self::Orbit,
            Self::Orbit => Self::Plan,
            Self::Plan => Self::Cinematic,
            Self::Cinematic if fleet => Self::Overview,
            Self::Cinematic | Self::Overview => Self::Chase,
        }
    }
}

/// The main camera.
#[derive(Component)]
pub struct MainCamera;

/// Orbit state and the smoothed point the cameras look at.
#[derive(Resource)]
pub struct Rig {
    yaw: f32,
    pitch: f32,
    distance: f32,
    focus: Vec3,
    clock: f32,
    /// The overview orbits the middle of the hall.
    ov_yaw: f32,
    ov_pitch: f32,
    ov_distance: f32,
    /// Height of the plan view that follows a robot.
    plan_height: f32,
    /// Where the fleet's cinematic camera stands, as an angle round the robot.
    cine_angle: f32,
}

pub struct LookPlugin {
    pub quality: Quality,
    pub mode: CameraMode,
    /// Film mode: the film module moves the camera and decides when the scene is ready.
    pub film: bool,
}

impl Plugin for LookPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(self.quality)
            .insert_resource(self.mode)
            .insert_resource(Ready::default())
            .insert_resource(Loading::default())
            .insert_resource(DirectionalLightShadowMap { size: self.quality.shadow_size() })
            .insert_resource(Rig {
                yaw: PI - 0.45,
                pitch: 0.30,
                distance: 4.8,
                focus: on_floor(START.0, START.1, 0.3),
                clock: 0.0,
                ov_yaw: -2.35,
                ov_pitch: 0.95,
                ov_distance: 21.0,
                plan_height: 13.0,
                cine_angle: 2.4,
            })
            .add_systems(Startup, spawn_camera);
        if self.film {
            app.add_systems(Update, (apply_quality, hide_roof).chain());
        } else {
            app.add_systems(
                Update,
                (check_ready, switch_keys, apply_quality, move_camera, hide_roof).chain(),
            );
        }
    }
}

fn spawn_camera(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    mut virtual_time: ResMut<Time<Virtual>>,
) {
    // Nothing is simulated until the scene is ready.
    virtual_time.pause();
    let cube = images.add(textures::hdr_to_cubemap("empty_warehouse_01.hdr", 256));
    commands.insert_resource(SkyCube(cube.clone()));
    commands.spawn((
        MainCamera,
        bevy::ui::IsDefaultUiCamera,
        Camera3d::default(),
        RenderLayers::from_layers(&[0, 1, 2, crate::environment::ROOF_LAYER]),
        Hdr,
        Msaa::Off,
        Exposure { ev100: ev100() },
        Tonemapping::TonyMcMapface,
        DebandDither::Enabled,
        Projection::Perspective(PerspectiveProjection {
            fov: 50f32.to_radians(),
            near: 0.08,
            far: 120.0,
            ..default()
        }),
        GeneratedEnvironmentMapLight {
            environment_map: cube,
            intensity: crate::look::SKY_INTENSITY,
            rotation: Quat::from_rotation_y(0.4),
            ..default()
        },
        Transform::from_xyz(-12.0, 4.0, 6.0).looking_at(Vec3::new(-6.0, 0.5, 1.0), Vec3::Y),
    ));
}

/// Waits for every model, then draws some frames, then lets simulated time run.
fn check_ready(
    mut frames: Local<u32>,
    mut waited: Local<f32>,
    real: Res<Time<Real>>,
    loading: Res<Loading>,
    assets: Res<AssetServer>,
    mut ready: ResMut<Ready>,
    mut virtual_time: ResMut<Time<Virtual>>,
) {
    if ready.0 {
        return;
    }
    if loading.0.iter().all(|h| assets.is_loaded_with_dependencies(h.id())) {
        *frames += 1;
        *waited += real.delta_secs();
    }
    // Shader pipelines compile in the background; give them time as well as frames.
    if *frames >= WARM_UP_FRAMES && *waited >= WARM_UP_SECONDS {
        ready.0 = true;
        virtual_time.unpause();
    }
}

fn switch_keys(
    keys: Res<ButtonInput<KeyCode>>,
    sim: Res<Sim>,
    mut mode: ResMut<CameraMode>,
    mut quality: ResMut<Quality>,
) {
    if keys.just_pressed(KeyCode::KeyC) {
        *mode = mode.next(sim.is_fleet());
    }
    if keys.just_pressed(KeyCode::KeyF) {
        *quality = quality.next();
    }
}

/// Add or remove the costly effects when the quality level changes.
fn apply_quality(
    quality: Res<Quality>,
    mut commands: Commands,
    camera: Single<Entity, With<MainCamera>>,
    mut shadow_map: ResMut<DirectionalLightShadowMap>,
    mut applied: Local<Option<Quality>>,
) {
    if *applied == Some(*quality) {
        return;
    }
    *applied = Some(*quality);
    shadow_map.size = quality.shadow_size();
    let mut cam = commands.entity(*camera);
    if std::env::var("DEPTHALL").is_ok() {
        cam.insert(bevy::core_pipeline::prepass::DepthPrepass);
    }
    match *quality {
        Quality::Low => {
            cam.remove::<(ScreenSpaceAmbientOcclusion, ContactShadows, Bloom)>()
                .insert(Smaa { preset: SmaaPreset::Low });
        }
        Quality::Medium => {
            cam.remove::<(ScreenSpaceAmbientOcclusion, ContactShadows)>().insert((
                Smaa { preset: SmaaPreset::Medium },
                Bloom { intensity: 0.12, ..Bloom::NATURAL },
            ));
        }
        Quality::High => {
            cam.insert((
                Smaa { preset: SmaaPreset::High },
                Bloom { intensity: 0.12, ..Bloom::NATURAL },
            ));
            if std::env::var("NOSSAO").is_err() {
                cam.insert(ScreenSpaceAmbientOcclusion {
                    quality_level: ScreenSpaceAmbientOcclusionQualityLevel::Medium,
                    ..default()
                });
            }
            if std::env::var("DEPTH").is_ok() {
                cam.insert(bevy::core_pipeline::prepass::DepthPrepass);
            }
            if std::env::var("NORMAL").is_ok() {
                cam.insert(bevy::core_pipeline::prepass::NormalPrepass);
            }
            if std::env::var("NOCONTACT").is_err() {
                cam.insert(ContactShadows::default());
            }
        }
    }
}

/// The roof, trusses and lamps are left out of the main view when the camera is above them,
/// so that the plan and the overview look down into the hall. The reflection camera keeps them.
pub(crate) fn hide_roof(
    mode: Res<CameraMode>,
    mut camera: Single<(&Transform, &mut RenderLayers), With<MainCamera>>,
) {
    let hidden = *mode == CameraMode::Plan || camera.0.translation.y > 4.7;
    let wanted = if hidden {
        RenderLayers::from_layers(&[0, 1, 2])
    } else {
        RenderLayers::from_layers(&[0, 1, 2, crate::environment::ROOF_LAYER])
    };
    if *camera.1 != wanted {
        *camera.1 = wanted;
    }
}

/// Whether the straight line between two points in the hall crosses no solid and no wall.
fn view_is_clear(layout: &Layout, a: (f32, f32), b: (f32, f32)) -> bool {
    let steps = ((a.0 - b.0).hypot(a.1 - b.1) / 0.15).ceil() as usize;
    (0..=steps).all(|k| {
        let t = k as f32 / steps.max(1) as f32;
        let (x, y) = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
        x.abs() < HALL.0 / 2.0 - 0.3
            && y.abs() < HALL.1 / 2.0 - 0.3
            && !layout.solids.iter().any(|s| {
                let r = s.rect;
                x > r.x0 - 0.15 && x < r.x1 + 0.15 && y > r.y0 - 0.15 && y < r.y1 + 0.15
            })
    })
}

/// Pull `camera` towards `from` until it is clear of racks, columns and walls (below their top).
fn keep_clear(layout: &Layout, from: Vec3, camera: Vec3) -> Vec3 {
    let inside = |p: Vec3| {
        let (x, y) = (p.x, -p.z);
        if x.abs() > HALL.0 / 2.0 - 0.3 || y.abs() > HALL.1 / 2.0 - 0.3 {
            return true;
        }
        p.y < 4.6
            && layout.solids.iter().any(|s| {
                let r = s.rect;
                x > r.x0 - 0.25 && x < r.x1 + 0.25 && y > r.y0 - 0.25 && y < r.y1 + 0.25
            })
    };
    if !inside(camera) {
        return camera;
    }
    let mut t = 1.0;
    while t > 0.05 {
        t -= 0.04;
        let p = from.lerp(camera, t);
        if !inside(p) {
            return p;
        }
    }
    from
}

#[allow(clippy::too_many_arguments)]
fn move_camera(
    mode: Res<CameraMode>,
    time: Res<Time<Real>>,
    sim: Res<Sim>,
    layout: Res<Layout>,
    mut rig: ResMut<Rig>,
    mouse: Res<ButtonInput<MouseButton>>,
    motion: Res<AccumulatedMouseMotion>,
    scroll: Res<AccumulatedMouseScroll>,
    windows: Query<&Window>,
    bodies: Query<(&Body, &Transform), Without<MainCamera>>,
    mut camera: Single<&mut Transform, With<MainCamera>>,
) {
    let Some((_, robot)) = bodies.iter().find(|(b, _)| **b == Body::Real(sim.selected)) else {
        return;
    };
    let fleet = sim.is_fleet();
    let dt = time.delta_secs().min(0.1);
    rig.clock += dt;
    let blend = 1.0 - (-5.0 * dt).exp();
    let target = robot.translation + Vec3::Y * 0.25;
    rig.focus = rig.focus.lerp(target, blend);
    let dragging = mouse.pressed(MouseButton::Left);
    let orbit = |yaw: &mut f32, pitch: &mut f32| {
        if dragging {
            *yaw -= motion.delta.x * 0.005;
            *pitch = (*pitch + motion.delta.y * 0.005).clamp(0.08, 1.45);
        }
    };
    let direction = |yaw: f32, pitch: f32| {
        Vec3::new(yaw.cos() * pitch.cos(), pitch.sin(), -yaw.sin() * pitch.cos())
    };

    let (position, look_at, up) = match *mode {
        CameraMode::Chase => {
            let back = robot.rotation * Vec3::new(-2.3, 0.0, 0.0);
            let p = robot.translation + back + Vec3::Y * 1.05;
            (p, rig.focus + Vec3::Y * 0.1 + robot.rotation * Vec3::X * 1.0, Vec3::Y)
        }
        CameraMode::Orbit => {
            let (mut yaw, mut pitch) = (rig.yaw, rig.pitch);
            orbit(&mut yaw, &mut pitch);
            (rig.yaw, rig.pitch) = (yaw, pitch);
            rig.distance = (rig.distance * (1.0 - scroll.delta.y * 0.08)).clamp(2.0, 22.0);
            let dir = direction(rig.yaw, rig.pitch);
            (rig.focus + dir * rig.distance, rig.focus, Vec3::Y)
        }
        CameraMode::Overview => {
            let (mut yaw, mut pitch) = (rig.ov_yaw, rig.ov_pitch);
            orbit(&mut yaw, &mut pitch);
            (rig.ov_yaw, rig.ov_pitch) = (yaw, pitch);
            rig.ov_distance = (rig.ov_distance * (1.0 - scroll.delta.y * 0.08)).clamp(6.0, 40.0);
            let focus = Vec3::new(1.0, 0.2, -0.5);
            (focus + direction(yaw, pitch) * rig.ov_distance, focus, Vec3::Y)
        }
        CameraMode::Plan if !fleet => (Vec3::new(0.0, 19.0, 0.0), Vec3::ZERO, Vec3::NEG_Z),
        CameraMode::Plan => {
            rig.plan_height = (rig.plan_height * (1.0 - scroll.delta.y * 0.08)).clamp(5.0, 21.0);
            // Follow the robot, but keep the view inside the hall where it fits.
            let aspect = windows.iter().next().map_or(1.8, |w| w.width() / w.height().max(1.0));
            let half_h = rig.plan_height * (25f32.to_radians()).tan();
            let half = Vec2::new(half_h * aspect, half_h);
            let limit = |extent: f32, half: f32| (extent / 2.0 - half).max(0.0);
            let c = Vec3::new(
                rig.focus.x.clamp(-limit(HALL.0, half.x), limit(HALL.0, half.x)),
                0.0,
                rig.focus.z.clamp(-limit(HALL.1, half.y), limit(HALL.1, half.y)),
            );
            (c + Vec3::Y * rig.plan_height, c, Vec3::NEG_Z)
        }
        CameraMode::Cinematic if !fleet => {
            // Low, beside the aisle, looking across the wet patch at the robot and the lamps.
            let patch = on_floor(0.8, -0.5, 0.0);
            let sway = (rig.clock * 0.1).sin() * 0.5;
            let p = on_floor(-3.0 + sway, -2.9 + 0.3 * sway, 0.34);
            let look = patch.lerp(target, 0.45) + Vec3::Y * 0.12;
            (p, look, Vec3::Y)
        }
        CameraMode::Cinematic => {
            // Low and to the side of the selected robot, staying where it sees the robot:
            // when a rack or a pallet gets between them, step round to the nearest clear angle.
            let robot_at = (rig.focus.x, -rig.focus.z);
            let spot = |angle: f32, distance: f32| {
                (robot_at.0 + angle.cos() * distance, robot_at.1 + angle.sin() * distance)
            };
            let clear = |angle: f32, distance: f32| {
                let p = spot(angle, distance);
                view_is_clear(&layout, p, robot_at)
            };
            let mut distance = 3.2;
            let mut angle = rig.cine_angle;
            if !clear(angle, distance) {
                let offsets = (1..=8).flat_map(|k| [k as f32, -(k as f32)]);
                let found = [3.2, 2.4, 1.8].into_iter().find_map(|d| {
                    offsets
                        .clone()
                        .map(|k| angle + k * std::f32::consts::FRAC_PI_4 / 2.0)
                        .find(|a| clear(*a, d))
                        .map(|a| (a, d))
                });
                if let Some((a, d)) = found {
                    (angle, distance) = (a, d);
                }
            }
            rig.cine_angle = angle + 0.03 * dt;
            let (x, y) = spot(angle, distance);
            (on_floor(x, y, 0.36), rig.focus + Vec3::Y * 0.05, Vec3::Y)
        }
    };
    let high = matches!(*mode, CameraMode::Plan | CameraMode::Overview);
    let position = if high { position } else { keep_clear(&layout, robot.translation, position) };
    let goal = Transform::from_translation(position).looking_at(look_at, up);
    let dragged = dragging && matches!(*mode, CameraMode::Orbit | CameraMode::Overview);
    if dragged || sim.time < 0.05 {
        **camera = goal;
    } else {
        let k = 1.0 - (-6.0 * dt).exp();
        camera.translation = camera.translation.lerp(goal.translation, k);
        camera.rotation = camera.rotation.slerp(goal.rotation, k);
    }
}

/// Main-pass resolution scale for the low quality level, applied by `floor.rs` together with
/// the reflection image size.
pub fn render_scale(q: Quality) -> f32 {
    q.render_scale()
}
