//! The small set of building blocks every card uses: card, label, value, bar, key cap.

use bevy::prelude::*;

pub const TEXT: Color = Color::srgb(0.93, 0.94, 0.96);
pub const DIM: Color = Color::srgb(0.66, 0.70, 0.76);
pub const ACCENT: Color = Color::srgb(1.0, 0.55, 0.12);
pub const GOOD: Color = Color::srgb(0.38, 0.86, 0.52);
pub const WARN: Color = Color::srgb(1.0, 0.76, 0.22);
pub const BAD: Color = Color::srgb(1.0, 0.38, 0.33);
pub const TRACK: Color = Color::srgba(1.0, 1.0, 1.0, 0.12);
pub const GLASS: Color = Color::srgba(0.035, 0.045, 0.06, 0.82);
const BORDER: Color = Color::srgba(1.0, 1.0, 1.0, 0.14);

/// Eight pixel grid.
pub const GRID: f32 = 8.0;

#[derive(Resource, Clone)]
pub struct Fonts {
    pub sans: Handle<Font>,
    pub sans_bold: Handle<Font>,
    pub mono: Handle<Font>,
    pub mono_bold: Handle<Font>,
}

impl Fonts {
    pub fn load(assets: &AssetServer) -> Self {
        Self {
            sans: assets.load("fonts/Inter-Regular.otf"),
            sans_bold: assets.load("fonts/Inter-SemiBold.otf"),
            mono: assets.load("fonts/JetBrainsMono-Regular.ttf"),
            mono_bold: assets.load("fonts/JetBrainsMono-Medium.ttf"),
        }
    }

    pub fn all(&self) -> [UntypedHandle; 4] {
        [
            self.sans.clone().untyped(),
            self.sans_bold.clone().untyped(),
            self.mono.clone().untyped(),
            self.mono_bold.clone().untyped(),
        ]
    }
}

#[derive(Clone, Copy)]
pub enum Face {
    Sans,
    SansBold,
    Mono,
    MonoBold,
}

fn font(fonts: &Fonts, face: Face, size: f32) -> TextFont {
    let handle = match face {
        Face::Sans => &fonts.sans,
        Face::SansBold => &fonts.sans_bold,
        Face::Mono => &fonts.mono,
        Face::MonoBold => &fonts.mono_bold,
    };
    TextFont { font: handle.clone().into(), font_size: FontSize::Px(size), ..default() }
}

/// The default card layout: a padded column. Callers override position, size and direction.
pub fn card_node() -> Node {
    Node {
        flex_direction: FlexDirection::Column,
        padding: UiRect::all(px(12)),
        row_gap: px(6),
        border: UiRect::all(px(1)),
        border_radius: BorderRadius::all(px(10)),
        position_type: PositionType::Absolute,
        ..default()
    }
}

/// A card: dark glass, 1 px border, 10 px radius.
pub fn card(node: Node) -> impl Bundle {
    (node, BackgroundColor(GLASS), BorderColor::all(BORDER))
}

/// Card title: small capitals-style caption.
pub fn title(p: &mut ChildSpawnerCommands, fonts: &Fonts, text: &str) {
    label(p, fonts, text.to_uppercase(), 12.0, Face::SansBold, DIM);
}

pub fn label<'a>(
    p: &'a mut ChildSpawnerCommands,
    fonts: &Fonts,
    text: impl Into<String>,
    size: f32,
    face: Face,
    color: Color,
) -> EntityCommands<'a> {
    p.spawn((Text::new(text), font(fonts, face, size), TextColor(color)))
}

/// A text whose content `field` supplies, in a box of fixed `width` (0 = as wide as needed).
pub fn value<F: Component>(
    p: &mut ChildSpawnerCommands,
    fonts: &Fonts,
    field: F,
    size: f32,
    face: Face,
    width: f32,
    align: Justify,
) -> Entity {
    let node = if width > 0.0 {
        Node { width: px(width), flex_shrink: 0.0, ..default() }
    } else {
        Node::default()
    };
    p.spawn((
        Text::new(""),
        font(fonts, face, size),
        TextColor(TEXT),
        TextLayout::justify(align),
        node,
        field,
    ))
    .id()
}

/// A horizontal bar track with a fill driven by `bar`; `mark` draws a tick at that fraction.
pub fn bar<B: Component>(
    p: &mut ChildSpawnerCommands,
    bar: B,
    width: Val,
    height: f32,
    mark: Option<f32>,
) {
    p.spawn((
        Node {
            width,
            height: px(height),
            flex_grow: if matches!(width, Val::Auto) { 1.0 } else { 0.0 },
            flex_shrink: 0.0,
            border_radius: BorderRadius::all(px(height / 2.0)),
            ..default()
        },
        BackgroundColor(TRACK),
    ))
    .with_children(|t| {
        t.spawn((
            Node {
                position_type: PositionType::Absolute,
                height: percent(100),
                border_radius: BorderRadius::all(px(height / 2.0)),
                ..default()
            },
            BackgroundColor(ACCENT),
            bar,
        ));
        if let Some(at) = mark {
            t.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: percent(at * 100.0),
                    top: px(-2),
                    width: px(2),
                    height: px(height + 4.0),
                    ..default()
                },
                BackgroundColor(TEXT),
            ));
        }
    });
}

/// A canvas drawn at run time: an image node of fixed logical size.
pub fn plot<P: Component>(p: &mut ChildSpawnerCommands, kind: P, size: Vec2) -> Entity {
    p.spawn((
        ImageNode::default(),
        Node { width: px(size.x), height: px(size.y), flex_shrink: 0.0, ..default() },
        kind,
    ))
    .id()
}

/// A row with items centred vertically.
pub fn row(gap: f32) -> Node {
    Node {
        flex_direction: FlexDirection::Row,
        align_items: AlignItems::Center,
        column_gap: px(gap),
        ..default()
    }
}

/// A key cap followed by its meaning, for the hint row and the key list.
pub fn key_hint(p: &mut ChildSpawnerCommands, fonts: &Fonts, key: &str, what: &str) {
    p.spawn(row(6.0)).with_children(|r| {
        if !key.is_empty() {
            r.spawn((
                Node {
                    padding: UiRect::axes(px(6), px(1)),
                    border: UiRect::all(px(1)),
                    border_radius: BorderRadius::all(px(4)),
                    ..default()
                },
                BorderColor::all(Color::srgba(1.0, 1.0, 1.0, 0.32)),
            ))
            .with_children(|k| {
                label(k, fonts, key, 12.0, Face::MonoBold, TEXT);
            });
        }
        label(r, fonts, what, 12.0, Face::Sans, DIM);
    });
}
