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

use crate::environment::Roof;
use crate::layout::{HALL, Layout, START};
use crate::robots::Body;
use crate::sim::{Loading, Ready, Sim, on_floor};
use crate::textures;

/// Exposure of the main camera and of the reflection camera, EV at ISO 100.
pub const EV100: f32 = 7.2;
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
}

impl CameraMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "chase" => Some(Self::Chase),
            "orbit" => Some(Self::Orbit),
            "plan" => Some(Self::Plan),
            "cinematic" => Some(Self::Cinematic),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Chase => "chase",
            Self::Orbit => "orbit",
            Self::Plan => "plan",
            Self::Cinematic => "cinematic",
        }
    }

    fn next(self) -> Self {
        match self {
            Self::Chase => Self::Orbit,
            Self::Orbit => Self::Plan,
            Self::Plan => Self::Cinematic,
            Self::Cinematic => Self::Chase,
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
}

pub struct LookPlugin {
    pub quality: Quality,
    pub mode: CameraMode,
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
            })
            .add_systems(Startup, spawn_camera)
            .add_systems(
                Update,
                (check_ready, switch_keys, apply_quality, move_camera, hide_roof).chain(),
            );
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
        Camera3d::default(),
        RenderLayers::from_layers(&[0, 1, 2]),
        Hdr,
        Msaa::Off,
        Exposure { ev100: EV100 },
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
    mut mode: ResMut<CameraMode>,
    mut quality: ResMut<Quality>,
) {
    if keys.just_pressed(KeyCode::KeyC) {
        *mode = mode.next();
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

fn hide_roof(mode: Res<CameraMode>, mut roof: Query<&mut Visibility, With<Roof>>) {
    for mut v in &mut roof {
        *v = if *mode == CameraMode::Plan { Visibility::Hidden } else { Visibility::Inherited };
    }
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
    bodies: Query<(&Body, &Transform), Without<MainCamera>>,
    mut camera: Single<&mut Transform, With<MainCamera>>,
) {
    let Some((_, robot)) = bodies.iter().find(|(b, _)| **b == Body::Real) else { return };
    let dt = time.delta_secs().min(0.1);
    rig.clock += dt;
    let blend = 1.0 - (-5.0 * dt).exp();
    let target = robot.translation + Vec3::Y * 0.25;
    rig.focus = rig.focus.lerp(target, blend);

    let (position, look_at, up) = match *mode {
        CameraMode::Chase => {
            let back = robot.rotation * Vec3::new(-2.3, 0.0, 0.0);
            let p = robot.translation + back + Vec3::Y * 1.05;
            (p, rig.focus + Vec3::Y * 0.1 + robot.rotation * Vec3::X * 1.0, Vec3::Y)
        }
        CameraMode::Orbit => {
            if mouse.pressed(MouseButton::Left) {
                rig.yaw -= motion.delta.x * 0.005;
                rig.pitch = (rig.pitch + motion.delta.y * 0.005).clamp(0.08, 1.45);
            }
            rig.distance = (rig.distance * (1.0 - scroll.delta.y * 0.08)).clamp(2.0, 22.0);
            let dir = Vec3::new(
                rig.yaw.cos() * rig.pitch.cos(),
                rig.pitch.sin(),
                -rig.yaw.sin() * rig.pitch.cos(),
            );
            (rig.focus + dir * rig.distance, rig.focus, Vec3::Y)
        }
        CameraMode::Plan => (Vec3::new(0.0, 19.0, 0.0), Vec3::ZERO, Vec3::NEG_Z),
        CameraMode::Cinematic => {
            // Low, beside the aisle, looking across the wet patch at the robot and the lamps.
            let patch = on_floor(0.8, -0.5, 0.0);
            let sway = (rig.clock * 0.1).sin() * 0.5;
            let p = on_floor(-3.0 + sway, -2.9 + 0.3 * sway, 0.34);
            let look = patch.lerp(target, 0.45) + Vec3::Y * 0.12;
            (p, look, Vec3::Y)
        }
    };
    let position = if *mode == CameraMode::Plan {
        position
    } else {
        keep_clear(&layout, robot.translation, position)
    };
    let goal = Transform::from_translation(position).looking_at(look_at, up);
    if (*mode == CameraMode::Orbit && mouse.pressed(MouseButton::Left)) || sim.time < 0.05 {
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
