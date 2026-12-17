//! The instrument overlay: top bar, alerts, Motion, Drivetrain, Floor, history, map and keys.
//!
//! Reads `Res<Sim>` (and the `Quality` and `CameraMode` resources) and never changes them.
//! Once per tenth of a second `data::refresh` takes a `Snap`; everything on screen is filled
//! from it, so numbers agree with each other and change at most ten times a second.

mod canvas;
mod cards;
mod data;
mod keys;
mod kit;
mod plots;

use std::collections::HashSet;

use bevy::prelude::*;

use cards::{GRAPH, Plot, WHEEL_VIEW};
use data::{Bar, Field, History, LOAD_MAX, Show, Snap, map_size};
use kit::Fonts;

use crate::sim::{Loading, SKID, Sim};

pub struct HudPlugin {
    /// Start with the full key list open.
    pub keys: bool,
    /// Whether key H works (it must not in automatic captures).
    pub interactive: bool,
    /// The film's dashboard: driver, gauge, stopping distance; no key hints.
    pub film: bool,
    /// A wide driver name in the top bar (the film's dashboard and `--stage`).
    pub wide_bar: bool,
}

impl Plugin for HudPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(HudFilm(self.film, self.wide_bar))
            .insert_resource(Snap { keys: self.keys, ..default() })
            .init_resource::<History>()
            .init_resource::<plots::MapCache>()
            .add_systems(Startup, spawn)
            .add_systems(
                Update,
                (data::refresh, apply_fields, apply_bars, apply_show, draw_plots).chain(),
            );
        if self.interactive {
            app.add_systems(Update, toggle_keys);
        }
    }
}

/// Whether the overlay is the film's.
#[derive(Resource)]
struct HudFilm(bool, bool);

fn spawn(
    mut commands: Commands,
    assets: Res<AssetServer>,
    mut loading: ResMut<Loading>,
    film: Res<HudFilm>,
) {
    let fonts = Fonts::load(&assets);
    loading.0.extend(fonts.all());
    cards::spawn_all(&mut commands, &fonts, film.0, film.1);
    commands.insert_resource(fonts);
}

fn toggle_keys(keys: Res<ButtonInput<KeyCode>>, mut snap: ResMut<Snap>) {
    if keys.just_pressed(KeyCode::KeyH) {
        snap.keys = !snap.keys;
        snap.serial = 0;
    }
}

fn apply_fields(snap: Res<Snap>, mut texts: Query<(&Field, &mut Text, &mut TextColor)>) {
    if !snap.is_changed() {
        return;
    }
    for (field, mut text, mut color) in &mut texts {
        let (new, tint) = field.text(&snap);
        if text.0 != new {
            text.0 = new;
        }
        color.set_if_neq(TextColor(tint));
    }
}

fn apply_bars(snap: Res<Snap>, mut bars: Query<(&Bar, &mut Node, &mut BackgroundColor)>) {
    if !snap.is_changed() {
        return;
    }
    for (bar, mut node, mut fill) in &mut bars {
        let (a, b, tint) = bar.fill(&snap);
        node.left = percent(100.0 * a.min(b));
        node.width = percent(100.0 * (a - b).abs());
        fill.set_if_neq(BackgroundColor(tint));
    }
}

fn apply_show(snap: Res<Snap>, mut shown: Query<(&Show, &mut Node)>) {
    if !snap.is_changed() {
        return;
    }
    for (show, mut node) in &mut shown {
        let display = if show.visible(&snap) { Display::Flex } else { Display::None };
        if node.display != display {
            node.display = display;
        }
    }
}

fn logical_size(node: &Node) -> Vec2 {
    let px = |v: Val| if let Val::Px(x) = v { x } else { 1.0 };
    Vec2::new(px(node.width), px(node.height))
}

#[allow(clippy::too_many_arguments)] // Bevy system parameters, each one needed
fn draw_plots(
    snap: Res<Snap>,
    sim: Res<Sim>,
    layout: Res<crate::layout::Layout>,
    history: Res<History>,
    mut cache: ResMut<plots::MapCache>,
    mut images: ResMut<Assets<Image>>,
    mut plots: Query<(Entity, &Plot, &mut Node, &mut ImageNode)>,
    mut ready: Local<HashSet<Entity>>,
) {
    if !snap.is_changed() {
        return;
    }
    for (entity, kind, mut node, mut image) in &mut plots {
        if *kind == Plot::Map {
            let Some(size) = map_size(&snap) else { continue };
            if logical_size(&node) != size {
                node.width = px(size.x);
                node.height = px(size.y);
            }
        }
        let size = logical_size(&node);
        let mut canvas = canvas::Canvas::new(size, snap.scale);
        match kind {
            Plot::Wheels => plots::wheels(&mut canvas, WHEEL_VIEW, &snap),
            Plot::Slip => {
                let series: Vec<f32> = history.slip.iter().copied().collect();
                plots::graph(
                    &mut canvas,
                    GRAPH,
                    &series,
                    data::SLIP_TOP,
                    SKID,
                    canvas::rgb(1.0, 0.76, 0.22),
                );
            }
            Plot::Load => {
                let series: Vec<f32> = history.load.iter().copied().collect();
                plots::graph(
                    &mut canvas,
                    GRAPH,
                    &series,
                    LOAD_MAX,
                    1.0,
                    canvas::rgb(1.0, 0.55, 0.12),
                );
            }
            Plot::Map => plots::map(&mut canvas, size, &sim, &layout, &mut cache),
            Plot::Ramp => plots::ramp(&mut canvas, size),
        }
        if ready.insert(entity) {
            image.image = images.add(canvas.image());
        } else if let Some(mut target) = images.get_mut(&image.image) {
            canvas.store(&mut target);
        }
    }
}
