//! Live viewer: drive one robot through a warehouse with wet, polished and dry floor.
//!
//! The translucent "ghost" gets exactly the same commands on an all-dry floor,
//! so the gap between the two robots is what the floor did.
//!
//! Sim axes (x forward, y left, z up) map to Bevy's as `(x, z, -y)`.

mod environment;
mod film;
mod floor;
mod geometry;
mod hud;
mod layout;
mod look;
mod maplayer;
mod robot_model;
mod robots;
mod select;
mod sim;
mod stock;
mod textures;

use bevy::{asset::AssetPlugin, diagnostic::FrameTimeDiagnosticsPlugin, prelude::*};
use gripmap_sim::CONTROL_STEP;

fn main() {
    if let Some(code) = film::cli(std::env::args().skip(1).collect()) {
        std::process::exit(code);
    }
    let options = sim::parse_args().unwrap_or_else(|message| {
        eprintln!("{message}");
        std::process::exit(2);
    });
    // Stray key presses must not disturb an automatic capture.
    let interactive = options.shot.is_none();
    let layout = layout::Layout::hall();
    let sim = match (&options.stage, options.fleet) {
        (Some(kind), _) => film::live_sim(kind, options.seed, &layout),
        (None, Some(n)) => sim::Sim::fleet(n, options.seed, &layout),
        (None, None) => {
            Ok(sim::Sim::single(options.demo, options.payload, options.tyre, &layout, options.seed))
        }
    }
    .unwrap_or_else(|message| {
        eprintln!("{message}");
        std::process::exit(2);
    });
    let mut sim = sim;
    sim.select(options.select - 1);
    let camera = options.camera.unwrap_or(if options.fleet.is_some() {
        look::CameraMode::Overview
    } else {
        look::CameraMode::Orbit
    });
    App::new()
        .add_plugins(
            DefaultPlugins
                .set(WindowPlugin {
                    primary_window: Some(Window {
                        title: "gripmap: FR-1 in the warehouse".into(),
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
        // If the machine cannot keep up, simulated time slows down (at most five control
        // steps per frame) instead of the frame rate collapsing.
        .insert_resource(Time::<Virtual>::from_max_delta(std::time::Duration::from_millis(100)))
        .insert_resource(sim)
        .insert_resource(layout)
        .insert_resource(sim::Shot {
            target: options.shot,
            fps: options.fps,
            frames: 0,
            seconds: 0.0,
        })
        .add_plugins((
            look::LookPlugin { quality: options.quality, mode: camera, film: false },
            environment::EnvironmentPlugin,
            floor::FloorPlugin,
            robot_model::RobotModelPlugin,
            robots::RobotsPlugin,
            maplayer::MapLayerPlugin { interactive, on: options.stage.is_some() },
            select::SelectPlugin { interactive },
            hud::HudPlugin {
                keys: options.keys,
                interactive,
                film: false,
                wide_bar: options.stage.is_some(),
            },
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
