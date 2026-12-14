//! Puts the FR-1 models into the scene: the real robot and its ghost follow the sim.

use bevy::prelude::*;
use fleet_sim::TyreType;

use crate::robot_model::{Look, RobotPose, Status, spawn_robot};
use crate::sim::{SKID, Sim};

/// The ghost stays hidden while it overlaps the robot: gap in metres and in radians.
const GHOST_GAP: f32 = 0.10;
const GHOST_TURN: f32 = 0.10;
/// How long the light strip keeps showing a warning, so that it does not flicker.
const HOLD_SECONDS: f32 = 0.4;

pub struct RobotsPlugin;

impl Plugin for RobotsPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, (spawn_models, place_robots, show_ghost).chain());
    }
}

#[derive(Component, Clone, Copy, PartialEq)]
pub enum Body {
    Real,
    Ghost,
}

/// Spawn both models, and again whenever the tyre or the payload changes.
fn spawn_models(
    mut commands: Commands,
    sim: Res<Sim>,
    old: Query<Entity, With<Body>>,
    mut shown: Local<Option<(TyreType, f32)>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    if *shown == Some((sim.tyre, sim.payload)) {
        return;
    }
    *shown = Some((sim.tyre, sim.payload));
    for entity in &old {
        commands.entity(entity).despawn();
    }
    let params = &sim.driver.robot.params;
    for (body, look) in [(Body::Real, Look::Real), (Body::Ghost, Look::Ghost)] {
        let root =
            spawn_robot(&mut commands, &mut meshes, &mut materials, &mut images, params, look);
        commands.entity(root).insert(body);
    }
}

pub fn place_robots(
    sim: Res<Sim>,
    fixed: Res<Time<Fixed>>,
    mut warning: Local<(f32, Status)>,
    mut bodies: Query<(&Body, &mut Transform, &mut RobotPose)>,
) {
    let alpha = fixed.overstep_fraction();
    let robot = &sim.driver.robot;
    let now = if robot.motors.iter().any(|m| m.load > 1.0) {
        Status::Overload
    } else if robot.wheels.iter().any(|w| w.slip_speed() > SKID) {
        Status::Slipping
    } else if sim.command != default() || robot.velocity().0.abs() > 0.02 {
        Status::Driving
    } else {
        Status::Idle
    };
    if matches!(now, Status::Overload | Status::Slipping) {
        *warning = (sim.time, now);
    }
    let held = (0.0..HOLD_SECONDS).contains(&(sim.time - warning.0));
    for (body, mut transform, mut pose) in &mut bodies {
        let driver = match body {
            Body::Real => &sim.driver,
            Body::Ghost => &sim.ghost,
        };
        *transform = driver.transform(alpha);
        pose.wheel_angle = driver.wheel_angle;
        pose.status = if held { warning.1 } else { now };
    }
}

fn show_ghost(sim: Res<Sim>, mut bodies: Query<(&Body, &mut Visibility)>) {
    let turn = fleet_sim::robot::wrap_angle(sim.driver.robot.yaw - sim.ghost.robot.yaw).abs();
    let apart = sim.ghost_gap() > GHOST_GAP || turn > GHOST_TURN;
    for (body, mut visibility) in &mut bodies {
        if *body == Body::Ghost {
            let wanted = if apart { Visibility::Inherited } else { Visibility::Hidden };
            visibility.set_if_neq(wanted);
        }
    }
}
