//! Spawns the cards. Every dynamic piece carries a `Field`, `Bar`, `Show` or `Plot`
//! component; `mod.rs` fills them from the snapshot.

use bevy::prelude::*;

use super::data::*;
use super::keys::{HINTS, KEYS};
use super::kit::*;

/// Images drawn with `Canvas`.
#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub enum Plot {
    Wheels,
    Slip,
    Load,
    Map,
    Ramp,
}

const TOP: f32 = 104.0;
const LEFT_WIDTH: f32 = 304.0;
const RIGHT_WIDTH: f32 = 346.0;
pub const WHEEL_VIEW: Vec2 = Vec2::new(122.0, 140.0);
pub const GRAPH: Vec2 = Vec2::new(256.0, 40.0);

pub fn spawn_all(commands: &mut Commands, fonts: &Fonts) {
    top_bar(commands, fonts);
    alerts(commands, fonts);
    motion(commands, fonts);
    floor_card(commands, fonts);
    drivetrain(commands, fonts);
    map_card(commands, fonts);
    history(commands, fonts);
    keys(commands, fonts);
}

/// A full-width, click-through strip that centres one card.
fn centred(bottom: Option<f32>, top: Option<f32>) -> Node {
    Node {
        position_type: PositionType::Absolute,
        left: px(0),
        right: px(0),
        bottom: bottom.map_or(Val::Auto, px),
        top: top.map_or(Val::Auto, px),
        justify_content: JustifyContent::Center,
        ..default()
    }
}

fn top_bar(commands: &mut Commands, fonts: &Fonts) {
    commands
        .spawn(card(Node {
            left: px(GRID),
            right: px(GRID),
            top: px(GRID),
            height: px(40),
            flex_direction: FlexDirection::Row,
            align_items: AlignItems::Center,
            justify_content: JustifyContent::SpaceBetween,
            padding: UiRect::axes(px(16), px(0)),
            ..card_node()
        }))
        .with_children(|bar| {
            bar.spawn(row(16.0)).with_children(|r| {
                label(r, fonts, "FR-1", 16.0, Face::SansBold, TEXT);
                value(r, fonts, Field::Mode, 13.0, Face::MonoBold, 64.0, Justify::Left);
                value(r, fonts, Field::Tyre, 13.0, Face::Sans, 0.0, Justify::Left);
            });
            value(bar, fonts, Field::Time, 14.0, Face::Mono, 0.0, Justify::Center);
            bar.spawn(row(16.0)).with_children(|r| {
                value(r, fonts, Field::Camera, 13.0, Face::Sans, 0.0, Justify::Right);
                value(r, fonts, Field::Fps, 13.0, Face::Mono, 64.0, Justify::Right);
            });
        });
}

fn alerts(commands: &mut Commands, fonts: &Fonts) {
    commands.spawn(Node { column_gap: px(8), ..centred(None, Some(56.0)) }).with_children(
        |strip| {
            for i in 0..2 {
                strip
                    .spawn((
                        card(Node {
                            position_type: PositionType::Relative,
                            flex_direction: FlexDirection::Row,
                            align_items: AlignItems::Center,
                            column_gap: px(8),
                            padding: UiRect::axes(px(12), px(5)),
                            ..card_node()
                        }),
                        Show::Alert(i),
                    ))
                    .with_children(|a| {
                        value(
                            a,
                            fonts,
                            Field::AlertTag(i),
                            12.0,
                            Face::SansBold,
                            0.0,
                            Justify::Left,
                        );
                        value(a, fonts, Field::AlertMsg(i), 13.0, Face::Sans, 0.0, Justify::Left);
                    });
            }
        },
    );
}

/// "cmd" or "now" tag, bar, value.
fn pair_row(p: &mut ChildSpawnerCommands, fonts: &Fonts, tag: &str, bar_id: Bar, field: Field) {
    p.spawn(row(8.0)).with_children(|r| {
        label(r, fonts, tag, 12.0, Face::Sans, DIM).insert(Node { width: px(28), ..default() });
        bar(r, bar_id, Val::Auto, 8.0, Some(0.5));
        value(r, fonts, field, 13.0, Face::Mono, 52.0, Justify::Right);
    });
}

fn block_title(p: &mut ChildSpawnerCommands, fonts: &Fonts, name: &str, unit: &str) {
    p.spawn(Node {
        justify_content: JustifyContent::SpaceBetween,
        margin: UiRect::top(px(4)),
        ..default()
    })
    .with_children(|r| {
        label(r, fonts, name, 13.0, Face::SansBold, TEXT);
        label(r, fonts, unit, 12.0, Face::Sans, DIM);
    });
}

fn motion(commands: &mut Commands, fonts: &Fonts) {
    commands
        .spawn((
            card(Node { left: px(GRID), top: px(TOP), width: px(LEFT_WIDTH), ..card_node() }),
            Show::Side,
        ))
        .with_children(|c| {
            title(c, fonts, "Motion");
            label(c, fonts, "Pushed off the dry path by", 13.0, Face::Sans, TEXT);
            c.spawn(Node { align_items: AlignItems::Baseline, column_gap: px(6), ..default() })
                .with_children(|r| {
                    value(r, fonts, Field::Gap, 40.0, Face::MonoBold, 0.0, Justify::Left);
                    label(r, fonts, "m", 16.0, Face::Sans, DIM);
                });
            label(c, fonts, "gap to the ghost: same commands, dry floor", 12.0, Face::Sans, DIM);
            block_title(c, fonts, "Speed", "m/s");
            pair_row(c, fonts, "cmd", Bar::SpeedCmd, Field::SpeedCmd);
            pair_row(c, fonts, "now", Bar::SpeedAct, Field::SpeedAct);
            block_title(c, fonts, "Turn rate", "rad/s");
            pair_row(c, fonts, "cmd", Bar::TurnCmd, Field::TurnCmd);
            pair_row(c, fonts, "now", Bar::TurnAct, Field::TurnAct);
            block_title(c, fonts, "Sideways speed", "m/s");
            pair_row(c, fonts, "now", Bar::Sideways, Field::Sideways);
        });
}

fn floor_card(commands: &mut Commands, fonts: &Fonts) {
    commands
        .spawn((
            card(Node { left: px(GRID), bottom: px(GRID), width: px(LEFT_WIDTH), ..card_node() }),
            Show::Floor,
        ))
        .with_children(|c| {
            c.spawn(Node { justify_content: JustifyContent::SpaceBetween, ..default() })
                .with_children(|r| {
                    title(r, fonts, "Grip under each wheel");
                    label(r, fonts, "0 to 1", 12.0, Face::Sans, DIM);
                });
            for (i, name) in WHEELS.iter().enumerate() {
                c.spawn(row(8.0)).with_children(|r| {
                    label(r, fonts, *name, 13.0, Face::SansBold, TEXT)
                        .insert(Node { width: px(22), ..default() });
                    bar(r, Bar::Grip(i), px(72), 8.0, None);
                    value(r, fonts, Field::Grip(i), 13.0, Face::Mono, 36.0, Justify::Right);
                    value(r, fonts, Field::Surface(i), 13.0, Face::Sans, 0.0, Justify::Left);
                });
            }
        });
}

fn drivetrain(commands: &mut Commands, fonts: &Fonts) {
    commands
        .spawn((card(Node { right: px(GRID), top: px(TOP), width: px(RIGHT_WIDTH), ..card_node() }), Show::Side))
        .with_children(|c| {
            c.spawn(Node { justify_content: JustifyContent::SpaceBetween, ..default() })
                .with_children(|r| {
                    title(r, fonts, "Drivetrain");
                    label(r, fonts, "per wheel: current, load, winding", 12.0, Face::Sans, DIM);
                });
            c.spawn(Node {
                justify_content: JustifyContent::SpaceBetween,
                align_items: AlignItems::Center,
                ..default()
            })
            .with_children(|g| {
                wheel_column(g, fonts, [0, 2]);
                plot(g, Plot::Wheels, WHEEL_VIEW);
                wheel_column(g, fonts, [1, 3]);
            });
            label(
                c,
                fonts,
                "wheel colour = slip (green, amber, red); arrow = tyre force. Tick = 100% of rating",
                12.0,
                Face::Sans,
                DIM,
            );
            c.spawn(Node { justify_content: JustifyContent::SpaceBetween, margin: UiRect::top(px(4)), ..default() })
                .with_children(|r| {
                    label(r, fonts, "Battery", 13.0, Face::SansBold, TEXT);
                    value(r, fonts, Field::Charge, 13.0, Face::MonoBold, 0.0, Justify::Center);
                    value(r, fonts, Field::Battery, 13.0, Face::Mono, 0.0, Justify::Right);
                });
            bar(c, Bar::Charge, Val::Auto, 8.0, None);
        });
}

/// Two stacked wheel cells (front above rear) of 108 px.
fn wheel_column(g: &mut ChildSpawnerCommands, fonts: &Fonts, wheels: [usize; 2]) {
    g.spawn(Node {
        width: px(100),
        height: px(WHEEL_VIEW.y),
        flex_direction: FlexDirection::Column,
        justify_content: JustifyContent::SpaceBetween,
        ..default()
    })
    .with_children(|col| {
        for i in wheels {
            col.spawn(Node { flex_direction: FlexDirection::Column, row_gap: px(3), ..default() })
                .with_children(|cell| {
                    cell.spawn(Node { justify_content: JustifyContent::SpaceBetween, ..default() })
                        .with_children(|r| {
                            label(r, fonts, WHEELS[i], 13.0, Face::SansBold, TEXT);
                            value(
                                r,
                                fonts,
                                Field::Current(i),
                                13.0,
                                Face::Mono,
                                64.0,
                                Justify::Right,
                            );
                        });
                    cell.spawn(row(6.0)).with_children(|r| {
                        bar(r, Bar::Load(i), Val::Auto, 8.0, Some(1.0 / LOAD_MAX));
                        value(r, fonts, Field::Load(i), 12.0, Face::Mono, 34.0, Justify::Right);
                    });
                    value(cell, fonts, Field::Temp(i), 12.0, Face::Mono, 0.0, Justify::Left);
                });
        }
    });
}

fn map_card(commands: &mut Commands, fonts: &Fonts) {
    commands
        .spawn((card(Node { right: px(GRID), bottom: px(GRID), ..card_node() }), Show::Map))
        .with_children(|c| {
            title(c, fonts, "Hall, grip colours");
            plot(c, Plot::Map, Vec2::new(320.0, 214.0));
            c.spawn(row(8.0)).with_children(|r| {
                label(r, fonts, "slippery", 12.0, Face::Sans, DIM);
                plot(r, Plot::Ramp, Vec2::new(56.0, 8.0));
                label(r, fonts, "grippy", 12.0, Face::Sans, DIM);
                for (text, fill, ring) in [("robot", ACCENT, false), ("ghost", TEXT, true)] {
                    r.spawn((
                        Node {
                            width: px(9),
                            height: px(9),
                            margin: UiRect::left(px(8)),
                            border: UiRect::all(px(if ring { 2 } else { 0 })),
                            border_radius: BorderRadius::all(px(5)),
                            ..default()
                        },
                        BackgroundColor(if ring { Color::NONE } else { fill }),
                        BorderColor::all(fill),
                    ));
                    label(r, fonts, text, 12.0, Face::Sans, DIM);
                }
            });
        });
}

fn history(commands: &mut Commands, fonts: &Fonts) {
    commands.spawn((centred(Some(44.0), None), Show::History)).with_children(|strip| {
        strip
            .spawn(card(Node {
                position_type: PositionType::Relative,
                width: px(424),
                ..card_node()
            }))
            .with_children(|c| {
                title(c, fonts, "Last 10 seconds");
                for (name, field, kind) in
                    [("Slip", Field::SlipNow, Plot::Slip), ("Load", Field::LoadNow, Plot::Load)]
                {
                    c.spawn(row(8.0)).with_children(|r| {
                        label(r, fonts, name, 13.0, Face::SansBold, TEXT)
                            .insert(Node { width: px(36), ..default() });
                        value(r, fonts, field, 13.0, Face::Mono, 76.0, Justify::Right);
                        plot(r, kind, GRAPH);
                    });
                }
                label(
                    c,
                    fonts,
                    "fastest wheel slip, highest motor load; dashed: skid limit, 100%",
                    12.0,
                    Face::Sans,
                    DIM,
                );
            });
    });
    // The hint row, always shown.
    commands.spawn(centred(Some(GRID), None)).with_children(|strip| {
        strip
            .spawn(card(Node {
                position_type: PositionType::Relative,
                flex_direction: FlexDirection::Row,
                column_gap: px(16),
                padding: UiRect::axes(px(14), px(6)),
                ..card_node()
            }))
            .with_children(|r| {
                for (key, what) in HINTS {
                    key_hint(r, fonts, key, what);
                }
            });
    });
}

fn keys(commands: &mut Commands, fonts: &Fonts) {
    commands.spawn((centred(Some(44.0), None), Show::Keys)).with_children(|strip| {
        strip
            .spawn(card(Node {
                position_type: PositionType::Relative,
                flex_direction: FlexDirection::Column,
                ..card_node()
            }))
            .with_children(|c| {
                title(c, fonts, "Keys");
                c.spawn(Node { column_gap: px(24), ..default() }).with_children(|cols| {
                    for half in KEYS.chunks(KEYS.len().div_ceil(2)) {
                        cols.spawn(Node {
                            flex_direction: FlexDirection::Column,
                            row_gap: px(6),
                            width: px(232),
                            ..default()
                        })
                        .with_children(|col| {
                            for (key, what) in half {
                                key_hint(col, fonts, key, what);
                            }
                        });
                    }
                });
            });
    });
}
