//! Live viewer: drive one robot through a warehouse with wet, polished and dry floor.
//!
//! The translucent "ghost" gets exactly the same commands on an all-dry floor,
//! so the gap between the two robots is what the floor did.
//!
//! Sim axes (x forward, y left, z up) map to Bevy's as `(x, z, -y)`.

mod environment;
mod floor;
mod geometry;
mod hud;
mod layout;
mod look;
mod robot_model;
mod robots;
mod sim;
mod stock;
mod textures;

use bevy::{asset::AssetPlugin, diagnostic::FrameTimeDiagnosticsPlugin, prelude::*};
use fleet_sim::CONTROL_STEP;

fn main() {
    let options = sim::parse_args().unwrap_or_else(|message| {
        eprintln!("{message}");
        std::process::exit(2);
    });
    // Stray key presses must not disturb an automatic capture.
    let interactive = options.shot.is_none();
    let layout = layout::Layout::hall();
    App::new()
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "fleet_rl: FR-1 in the warehouse".into(),
                        resolution: options.size.into(),
                        // An explicit --size must be honoured by the window manager.
                        resizable: !options.sized,
                        // Measuring frame time must not be capped by the display.
                        present_mode: if options.fps {
                            bevy::window::PresentMode::AutoNoVsync
                        } else {
                            bevy::window::PresentMode::AutoVsync
                        },
                        ..default()
                    }),
                    ..default()
                })
                .set(AssetPlugin {
                    file_path: textures::asset_root().to_string_lossy().into_owned(),
                    ..default()
                }),
        )
        .add_plugins(FrameTimeDiagnosticsPlugin::default())
        .insert_resource(ClearColor(Color::srgb(0.02, 0.02, 0.025)))
        .insert_resource(Time::<Fixed>::from_seconds(CONTROL_STEP as f64))
        .insert_resource(sim::Sim::new(options.demo, options.payload, options.tyre, &layout))
        .insert_resource(layout)
        .insert_resource(sim::Shot {
            target: options.shot,
            fps: options.fps,
            frames: 0,
            seconds: 0.0,
        })
        .add_plugins((
            look::LookPlugin { quality: options.quality, mode: options.camera },
            environment::EnvironmentPlugin,
            floor::FloorPlugin,
            robot_model::RobotModelPlugin,
            robots::RobotsPlugin,
            hud::HudPlugin { keys: options.keys, interactive },
        ))
        .add_systems(FixedUpdate, sim::simulate.run_if(sim::is_ready))
        .add_systems(
            Update,
            (sim::keyboard.run_if(move || interactive), sim::draw_trails, sim::take_shot)
                .chain()
                .before(robots::place_robots),
        )
        .run();
}
