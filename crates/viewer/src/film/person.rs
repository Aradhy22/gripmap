//! The person who steps into the aisle (what a protective stop reacts to), and the markings of
//! the overhead versions.
//!
//! The figure is "Man" by Quaternius (CC0, see `assets/CREDITS.md`) with its own walk and idle
//! animations, in one matt grey and a hi-vis vest. It walks in from the edge of the aisle,
//! reaching the lane when the safety system cuts in, turns to face the robot and stands. If the
//! robot goes past the 0.70 m limit the person steps back at the last moment (the robot's physics
//! is untouched); if it stops in time the person walks out of the aisle before it drives on.
//! Place and timing come from the track of the run; the robot is not told.

use bevy::{
    animation::{AnimationPlayer, RepeatAnimation},
    gltf::GltfAssetLabel,
    light::NotShadowCaster,
    prelude::*,
};

use super::track::Track;
use crate::sim::Loading;

/// How far ahead of the robot's centre, along the route, the person stands, m.
pub const AHEAD: f32 = 1.35;
/// The distance of the task's limit, m.
pub const LIMIT: f32 = 0.70;
/// Distance from the robot's centre to its front edge, m.
pub const FRONT: f32 = 0.38;
const WALK_SPEED: f32 = 1.35;
/// Where the person starts, to the side of the lane centre, m.
const SIDE: f32 = 1.55;
/// The lane edge the robot sweeps (half its width), m.
const LANE_EDGE: f32 = 0.30;
/// Distance the person steps back, and how fast, m and m/s.
const BACK: f32 = 0.9;
const BACK_SPEED: f32 = 1.5;
/// Metres walked per cycle of the walk animation, and the lengths of the clips, s.
const STRIDE: f32 = 1.45;
const WALK_LEN: f32 = 1.0417;
const IDLE_LEN: f32 = 4.1667;
/// Scale that makes the model 1.75 m tall.
const MODEL_SCALE: f32 = 0.36;
const MODEL_FILE: &str = "models/person/Man.glb";
/// Animation numbers in the file.
const IDLE_CLIP: usize = 2;
const WALK_CLIP: usize = 10;

#[derive(Resource, Clone, Copy, Debug)]
pub struct PersonPlan {
    /// Simulated time at which the safety system cuts in, and the robot's place then.
    pub trigger_t: f32,
    pub at: (f32, f32),
    /// Unit direction of the route there.
    pub dir: (f32, f32),
    /// When the robot came to rest after the trigger, where, and its heading.
    pub rest: (f32, (f32, f32), f32),
    /// When the robot went past the limit (the person steps back), if it did.
    pub fail: Option<f32>,
}

/// What the person does at one moment.
#[derive(Clone, Copy, Debug)]
pub struct PersonState {
    pub pos: (f32, f32),
    pub yaw: f32,
    /// Metres walked in the direction faced (negative: backwards), for the walk animation.
    pub clock: f32,
    /// 1 while walking, 0 standing.
    pub walking: f32,
}

fn smooth01(u: f32) -> f32 {
    super::camera::smooth(u)
}

impl PersonPlan {
    pub fn from_track(track: &Track) -> Option<Self> {
        let (t, at) = track.trigger?;
        let s = track.at(t);
        let rest = track
            .samples
            .iter()
            .find(|q| q.t > t + 0.2 && q.v < 0.02)
            .map_or((track.duration(), (s.x, s.y), s.yaw), |q| (q.t, (q.x, q.y), q.yaw));
        Some(Self { trigger_t: t, at, dir: (s.yaw.cos(), s.yaw.sin()), rest, fail: track.fail_t })
    }

    fn normal(&self) -> (f32, f32) {
        (-self.dir.1, self.dir.0)
    }

    /// Where the person stands (sim axes).
    pub fn stand(&self) -> (f32, f32) {
        (self.at.0 + self.dir.0 * AHEAD, self.at.1 + self.dir.1 * AHEAD)
    }

    /// The robot's front edge when the safety system cut in, and the limit 0.70 m beyond it: the
    /// task's rule (at rest within 0.70 m of where it was triggered) is the same for the front as
    /// for the centre.
    pub fn front_at_trigger(&self) -> (f32, f32) {
        (self.at.0 + self.dir.0 * FRONT, self.at.1 + self.dir.1 * FRONT)
    }

    pub fn limit_point(&self) -> (f32, f32) {
        (self.at.0 + self.dir.0 * (FRONT + LIMIT), self.at.1 + self.dir.1 * (FRONT + LIMIT))
    }

    /// Where the robot's front stopped, and when (simulated time).
    pub fn rest_front(&self) -> (f32, (f32, f32)) {
        let (t, p, yaw) = self.rest;
        (t, (p.0 + yaw.cos() * FRONT, p.1 + yaw.sin() * FRONT))
    }

    /// Whether the robot ended beyond the limit (centre travel more than 0.70 m).
    pub fn beyond_limit(&self) -> bool {
        let (_, p, _) = self.rest;
        (p.0 - self.at.0).hypot(p.1 - self.at.1) > LIMIT
    }

    pub fn state(&self, t: f32) -> PersonState {
        let n = self.normal();
        let stand = self.stand();
        let yaw_in = n.1.atan2(n.0);
        let yaw_face = (-self.dir.1).atan2(-self.dir.0);
        let yaw_out = (-n.1).atan2(-n.0);
        // Walking in: the lane edge is crossed at the moment of the trigger.
        let t0 = self.trigger_t - (SIDE - LANE_EDGE) / WALK_SPEED;
        let t_in = SIDE / WALK_SPEED;
        let arrived = t0 + t_in;
        let w = ((t - t0) / t_in).clamp(0.0, 1.0);
        let mut pos = (stand.0 - n.0 * SIDE * (1.0 - w), stand.1 - n.1 * SIDE * (1.0 - w));
        let mut clock = SIDE * w;
        let mut walking = if w > 0.0 && w < 1.0 { 1.0 } else { 0.0 };
        let turn = smooth01((t - arrived) / 0.5);
        let mut yaw = yaw_in + gripmap_sim::robot::wrap_angle(yaw_face - yaw_in) * turn;
        match self.fail {
            Some(f) => {
                // Steps back, still facing the robot, as it passes the limit.
                let s0 = (f - 0.15).max(arrived + 0.3);
                let dur = BACK / BACK_SPEED;
                let u = ((t - s0) / dur).clamp(0.0, 1.0);
                pos = (stand.0 + self.dir.0 * BACK * u, stand.1 + self.dir.1 * BACK * u);
                clock = SIDE - BACK * u;
                walking = if u > 0.0 && u < 1.0 { 1.0 } else { 0.0 };
                if t < s0 {
                    pos = stand;
                    clock = SIDE;
                    walking = if w > 0.0 && w < 1.0 { 1.0 } else { 0.0 };
                    if t < arrived {
                        pos = (stand.0 - n.0 * SIDE * (1.0 - w), stand.1 - n.1 * SIDE * (1.0 - w));
                        clock = SIDE * w;
                    }
                }
            }
            None => {
                // Walks out of the aisle once the robot has stopped, before it drives on.
                let l0 = self.rest.0 + 0.3;
                let dur = SIDE / WALK_SPEED;
                if t > l0 {
                    let u = ((t - l0) / dur).clamp(0.0, 1.0);
                    pos = (stand.0 - n.0 * SIDE * u, stand.1 - n.1 * SIDE * u);
                    clock = SIDE + SIDE * u;
                    walking = if u > 0.0 && u < 1.0 { 1.0 } else { 0.0 };
                    let to = smooth01((t - l0) / 0.35);
                    yaw = yaw_face + gripmap_sim::robot::wrap_angle(yaw_out - yaw_face) * to;
                }
            }
        }
        PersonState { pos, yaw, clock, walking }
    }
}

#[derive(Component)]
pub struct Person;

#[derive(Resource)]
pub struct PersonAssets {
    graph: Handle<AnimationGraph>,
    walk: AnimationNodeIndex,
    idle: AnimationNodeIndex,
    grey: Handle<StandardMaterial>,
    dark: Handle<StandardMaterial>,
    vest: Handle<StandardMaterial>,
}

/// The 0.70 m line, the trigger and the resting place.
#[derive(Component)]
pub enum Marking {
    Limit,
    Trigger,
    Rest,
}

#[allow(clippy::too_many_arguments)]
pub fn spawn_person(
    mut commands: Commands,
    mut graphs: ResMut<Assets<AnimationGraph>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut images: ResMut<Assets<Image>>,
    mut loading: ResMut<Loading>,
    assets: Res<AssetServer>,
    plan: Option<Res<PersonPlan>>,
) {
    if plan.is_none() {
        return;
    }
    let clip = |i: usize| assets.load(GltfAssetLabel::Animation(i).from_asset(MODEL_FILE));
    let (idle, walk) = (clip(IDLE_CLIP), clip(WALK_CLIP));
    let scene = assets.load(GltfAssetLabel::Scene(0).from_asset(MODEL_FILE));
    loading.0.push(idle.clone().untyped());
    loading.0.push(walk.clone().untyped());
    loading.0.push(scene.clone().untyped());
    let (graph, nodes) = AnimationGraph::from_clips([walk, idle]);
    let matte =
        |c: Color| StandardMaterial { base_color: c, perceptual_roughness: 0.9, ..default() };
    commands.insert_resource(PersonAssets {
        graph: graphs.add(graph),
        walk: nodes[0],
        idle: nodes[1],
        grey: materials.add(matte(Color::srgb(0.70, 0.70, 0.68))),
        dark: materials.add(matte(Color::srgb(0.25, 0.25, 0.26))),
        vest: materials.add(matte(Color::srgb(0.80, 0.88, 0.08))),
    });
    let root = commands
        .spawn((Person, Transform::default(), Visibility::Hidden, InheritedVisibility::default()))
        .id();
    // The model faces +z; the person's own forward is +x.
    commands.spawn((
        WorldAssetRoot(scene),
        Transform::from_rotation(Quat::from_rotation_y(std::f32::consts::FRAC_PI_2))
            .with_scale(Vec3::splat(MODEL_SCALE)),
        ChildOf(root),
    ));
    let shadow =
        super::blob::make(&mut images, &mut meshes, &mut materials, (0.5, 0.42), 2.0, 0.55);
    super::blob::spawn(&mut commands, &shadow, root);
}

/// Start the walk and idle clips (held at a time set every frame) when the model's player appears.
pub fn setup_player(
    mut commands: Commands,
    assets: Option<Res<PersonAssets>>,
    mut players: Query<(Entity, &mut AnimationPlayer), Added<AnimationPlayer>>,
) {
    let Some(a) = assets else { return };
    for (e, mut player) in &mut players {
        commands.entity(e).insert(AnimationGraphHandle(a.graph.clone()));
        player.play(a.walk).set_speed(0.0).set_repeat(RepeatAnimation::Forever);
        player.play(a.idle).set_speed(0.0).set_repeat(RepeatAnimation::Forever);
    }
}

type NewMaterial = (Added<MeshMaterial3d<StandardMaterial>>, Without<NotShadowCaster>);

/// One matt grey for the figure and a hi-vis vest instead of the shirt.
pub fn recolour(
    assets: Option<Res<PersonAssets>>,
    persons: Query<(), With<Person>>,
    parents: Query<&ChildOf>,
    standard: Res<Assets<StandardMaterial>>,
    mut meshes: Query<(Entity, &mut MeshMaterial3d<StandardMaterial>), NewMaterial>,
) {
    let Some(a) = assets else { return };
    for (e, mut m) in &mut meshes {
        let mut up = e;
        let mut found = false;
        for _ in 0..16 {
            if persons.contains(up) {
                found = true;
                break;
            }
            match parents.get(up) {
                Ok(p) => up = p.parent(),
                Err(_) => break,
            }
        }
        if !found {
            continue;
        }
        let c = standard.get(&m.0).map_or(LinearRgba::WHITE, |s| s.base_color.to_linear());
        m.0 = if (c.red - 0.1307).abs() < 0.02 && (c.green - 0.1712).abs() < 0.02 {
            a.vest.clone()
        } else if c.red < 0.025 {
            a.dark.clone()
        } else {
            a.grey.clone()
        };
    }
}

type PersonQuery = (&'static mut Transform, &'static mut Visibility);

pub fn animate_person(
    plan: Option<Res<PersonPlan>>,
    assets: Option<Res<PersonAssets>>,
    clock: Res<super::render::FilmClock>,
    mut person: Query<PersonQuery, With<Person>>,
    mut players: Query<&mut AnimationPlayer>,
) {
    let (Some(plan), Some(assets)) = (plan, assets) else { return };
    let t = clock.sim_t;
    let s = plan.state(t);
    for (mut tf, mut vis) in &mut person {
        *tf =
            Transform::from_xyz(s.pos.0, 0.0, -s.pos.1).with_rotation(Quat::from_rotation_y(s.yaw));
        *vis = Visibility::Inherited;
    }
    for mut player in &mut players {
        if let Some(a) = player.animation_mut(assets.walk) {
            a.seek_to((s.clock / STRIDE * WALK_LEN).rem_euclid(WALK_LEN))
                .set_weight(s.walking.max(0.001));
        }
        if let Some(a) = player.animation_mut(assets.idle) {
            a.seek_to(t.rem_euclid(IDLE_LEN)).set_weight((1.0 - s.walking).max(0.001));
        }
    }
}

pub fn spawn_markings(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    plan: Option<Res<PersonPlan>>,
    cfg: Res<super::render::FilmConfig>,
) {
    let Some(plan) = plan else { return };
    if !cfg.limit_line {
        return;
    }
    let glow = |r: f32, g: f32, b: f32| StandardMaterial {
        base_color: Color::srgba(r, g, b, 1.0),
        emissive: LinearRgba::rgb(r, g, b) * 60.0,
        unlit: true,
        ..default()
    };
    let white = materials.add(glow(1.0, 1.0, 1.0));
    let beyond = plan.beyond_limit();
    let rest_mat = materials.add(if beyond { glow(1.0, 0.12, 0.08) } else { glow(0.1, 1.0, 0.25) });
    let yaw = plan.dir.1.atan2(plan.dir.0);
    let across = Vec2::new(-plan.dir.1, plan.dir.0);
    let mut put = |commands: &mut Commands,
                   kind: Marking,
                   at: Vec2,
                   size: Vec2,
                   mat: &Handle<StandardMaterial>| {
        commands.spawn((
            kind,
            Mesh3d(meshes.add(Cuboid::new(size.x, 0.004, size.y))),
            MeshMaterial3d(mat.clone()),
            Transform::from_xyz(at.x, 0.014, -at.y).with_rotation(Quat::from_rotation_y(yaw)),
            Visibility::Hidden,
            NotShadowCaster,
        ));
    };
    let v = |p: (f32, f32)| Vec2::new(p.0, p.1);
    // The limit: a solid white line, 4 cm wide, across the robot's width and a little more.
    put(&mut commands, Marking::Limit, v(plan.limit_point()), Vec2::new(0.04, 1.0), &white);
    // The trigger: thin dashes where the robot's front was when the person stepped in.
    for k in -3..=3 {
        let c = v(plan.front_at_trigger()) + across * (k as f32 * 0.15);
        put(&mut commands, Marking::Trigger, c, Vec2::new(0.025, 0.09), &white);
    }
    // The resting place of the front: a filled bar, green inside the limit, red beyond it.
    put(&mut commands, Marking::Rest, v(plan.rest_front().1), Vec2::new(0.11, 0.62), &rest_mat);
}

pub fn show_markings(
    plan: Option<Res<PersonPlan>>,
    clock: Res<super::render::FilmClock>,
    mut marks: Query<(&Marking, &mut Visibility)>,
) {
    let Some(plan) = plan else { return };
    let t = clock.sim_t;
    for (m, mut v) in &mut marks {
        let on = match m {
            Marking::Limit | Marking::Trigger => t >= plan.trigger_t - 0.4,
            Marking::Rest => t >= plan.rest_front().0,
        };
        *v = if on { Visibility::Inherited } else { Visibility::Hidden };
    }
}
