//! Plain data: hall size, racks, props, floor zones, puddles and solid rectangles.
//!
//! Everything is in sim axes (x forward, y left, metres, hall centred on the origin).
//! `environment.rs` turns this into geometry; `sim.rs` uses the solid rectangles
//! for the collision reset; `floor.rs` bakes the markings.

use std::f32::consts::FRAC_PI_2;

use fleet_sim::{Floor, Surface, rng::Rng};

/// Hall size and height, m.
pub const HALL: (f32, f32) = (24.0, 16.0);
pub const HEIGHT: f32 = 6.0;
/// Robot start pose and the half extents of its footprint (covers, bumper and wheels), m.
pub const START: (f32, f32, f32) = (-7.0, -1.6, 0.0);
pub const FOOTPRINT: (f32, f32) = (0.38, 0.30);

/// Rack geometry, m.
pub const BAY: f32 = 2.7;
pub const RACK_HEIGHT: f32 = 4.5;
/// Height of the top of each beam level above the floor.
pub const BEAM_LEVELS: [f32; 2] = [1.5, 3.0];

#[derive(Clone, Copy, Debug)]
pub struct Rect {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
}

impl Rect {
    pub const fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self { x0, y0, x1, y1 }
    }

    pub fn centre(&self) -> (f32, f32) {
        ((self.x0 + self.x1) / 2.0, (self.y0 + self.y1) / 2.0)
    }

    pub fn size(&self) -> (f32, f32) {
        (self.x1 - self.x0, self.y1 - self.y0)
    }

    /// Whether an oriented box (centre, half extents, yaw) overlaps this rectangle.
    pub fn hits_box(&self, x: f32, y: f32, half: (f32, f32), yaw: f32) -> bool {
        let (s, c) = yaw.sin_cos();
        let (cx, cy) = self.centre();
        let (hx, hy) = (self.size().0 / 2.0, self.size().1 / 2.0);
        let (dx, dy) = (cx - x, cy - y);
        // Axis aligned axes: extent of the box along x and y.
        let ex = half.0 * c.abs() + half.1 * s.abs();
        let ey = half.0 * s.abs() + half.1 * c.abs();
        if dx.abs() > hx + ex || dy.abs() > hy + ey {
            return false;
        }
        // Box axes: extent of the rectangle along them.
        let (ax, ay) = (c, s);
        let (bx, by) = (-s, c);
        let ra = hx * ax.abs() + hy * ay.abs();
        let rb = hx * bx.abs() + hy * by.abs();
        (dx * ax + dy * ay).abs() <= half.0 + ra && (dx * bx + dy * by).abs() <= half.1 + rb
    }
}

/// Something the robot must not drive into.
#[derive(Clone, Debug)]
pub struct Solid {
    pub rect: Rect,
    pub name: &'static str,
}

/// One row of pallet racking along x.
#[derive(Clone, Debug)]
pub struct RackRow {
    /// Footprint.
    pub rect: Rect,
    pub bays: usize,
    pub seed: u64,
    /// Which side the pick aisle is on: +1 towards +y, -1 towards -y.
    pub front: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PropKind {
    /// Pallet with boxes stacked on it.
    BoxPallet,
    /// Pallet with plastic crates.
    CratePallet,
    /// Pallet with drums.
    DrumPallet,
    Barrel,
    Barrel03,
    ToolCart,
    ToolChest,
    Ladder,
    HandTruck,
    WoodenCrate,
    PlasticContainer,
    Extinguisher,
    /// Packing table with boxes.
    Table,
    Desk,
    Shelf,
    Bollard,
}

#[derive(Clone, Copy, Debug)]
pub struct Prop {
    pub kind: PropKind,
    pub x: f32,
    pub y: f32,
    /// Yaw about the vertical, radians (counter-clockwise seen from above).
    pub yaw: f32,
    pub seed: u64,
}

/// A marked area in front of a dock.
#[derive(Clone, Copy, Debug)]
pub struct Dock {
    /// Centre along the east wall.
    pub y: f32,
    pub width: f32,
}

#[derive(Clone, Debug, bevy::prelude::Resource)]
pub struct Layout {
    pub racks: Vec<RackRow>,
    pub props: Vec<Prop>,
    pub docks: Vec<Dock>,
    pub solids: Vec<Solid>,
    /// Ceiling lamps, sim x, y.
    pub lamps: Vec<(f32, f32)>,
    /// Truss positions along x.
    pub trusses: Vec<f32>,
    /// Steel columns (centre x, y).
    pub columns: Vec<(f32, f32)>,
    pub office: Rect,
    pub packing: Rect,
    /// Main aisle half width.
    pub aisle: f32,
}

fn prop(kind: PropKind, x: f32, y: f32, yaw: f32, seed: u64) -> Prop {
    Prop { kind, x, y, yaw, seed }
}

impl Layout {
    #[allow(clippy::vec_init_then_push)] // one line per prop reads better than a vec! literal
    pub fn hall() -> Self {
        let rows: [(f32, f32, usize, f32, f32); 4] = [
            // x start, y near wall edge, bays, front direction, y of inner face
            (-7.5, 6.55, 5, -1.0, 7.65),
            (-6.0, 3.4, 4, 1.0, 4.5),
            (-11.0, -7.65, 7, 1.0, -6.55),
            (-9.5, -4.5, 5, -1.0, -3.4),
        ];
        let racks: Vec<RackRow> = rows
            .iter()
            .enumerate()
            .map(|(i, &(x0, y0, bays, front, y1))| RackRow {
                rect: Rect::new(x0, y0, x0 + bays as f32 * BAY, y1),
                bays,
                seed: 100 + i as u64,
                front,
            })
            .collect();

        let office = Rect::new(-12.0, 3.5, -8.0, 8.0);
        let packing = Rect::new(7.0, 2.5, 12.0, 8.0);
        let docks = vec![Dock { y: 0.0, width: 3.4 }, Dock { y: -5.0, width: 3.2 }];

        let mut props = Vec::new();
        // Floor pallets in the staging strips and on the south side.
        props.push(prop(PropKind::BoxPallet, -9.5, -2.7, 0.05, 1));
        props.push(prop(PropKind::BoxPallet, -8.2, -2.8, -0.04, 2));
        props.push(prop(PropKind::CratePallet, 5.5, -2.7, 0.0, 3));
        props.push(prop(PropKind::DrumPallet, 8.6, -2.7, 0.1, 4));
        props.push(prop(PropKind::BoxPallet, -10.0, 2.8, 0.03, 5));
        props.push(prop(PropKind::BoxPallet, 5.8, 2.8, -0.06, 6));
        props.push(prop(PropKind::BoxPallet, 3.0, -5.6, 0.0, 7));
        props.push(prop(PropKind::CratePallet, 9.5, -7.0, 0.08, 8));
        props.push(prop(PropKind::BoxPallet, 10.2, -5.7, -0.1, 9));
        props.push(prop(PropKind::DrumPallet, -7.0, 5.2, 1.57, 10));
        props.push(prop(PropKind::BoxPallet, 0.5, 5.3, 1.5, 11));
        props.push(prop(PropKind::BoxPallet, 2.8, 5.1, 1.62, 12));
        props.push(prop(PropKind::Barrel, -11.2, -3.2, 0.0, 13));
        props.push(prop(PropKind::Barrel03, -11.3, -2.4, 0.0, 14));
        props.push(prop(PropKind::Barrel, 11.3, 2.6, 0.0, 15));
        props.push(prop(PropKind::WoodenCrate, -3.0, 5.6, 0.2, 16));
        props.push(prop(PropKind::PlasticContainer, 6.7, -3.2, 0.4, 17));
        props.push(prop(PropKind::Ladder, 6.3, 7.7, 0.0, 18));
        props.push(prop(PropKind::HandTruck, -5.4, 2.6, 0.5, 19));
        props.push(prop(PropKind::Extinguisher, -11.75, -0.7, FRAC_PI_2, 20));
        props.push(prop(PropKind::Extinguisher, 11.75, -7.2, -FRAC_PI_2, 21));
        // Packing corner.
        props.push(prop(PropKind::Table, 9.0, 3.6, 0.0, 30));
        props.push(prop(PropKind::Table, 9.0, 5.3, 0.0, 31));
        props.push(prop(PropKind::ToolCart, 11.0, 4.4, 1.57, 32));
        props.push(prop(PropKind::ToolChest, 11.3, 6.6, -1.57, 33));
        props.push(prop(PropKind::CratePallet, 7.8, 7.0, 0.0, 34));
        props.push(prop(PropKind::HandTruck, 11.4, 7.5, 0.3, 35));
        // Office.
        props.push(prop(PropKind::Desk, -10.3, 6.9, 0.0, 40));
        props.push(prop(PropKind::Desk, -10.3, 4.9, std::f32::consts::PI, 41));
        props.push(prop(PropKind::Shelf, -11.7, 5.9, 1.57, 42));
        // Dock bollards.
        for dock in &docks {
            for side in [-1.0, 1.0] {
                props.push(prop(
                    PropKind::Bollard,
                    11.5,
                    dock.y + side * (dock.width / 2.0 + 0.5),
                    0.0,
                    50,
                ));
            }
        }

        let mut columns = Vec::new();
        for x in [-6.0, 0.0, 6.0] {
            columns.push((x, 7.85));
            columns.push((x, -7.85));
        }
        for y in [-4.0, 4.0] {
            columns.push((11.85, y));
            columns.push((-11.85, y));
        }

        let mut solids: Vec<Solid> =
            racks.iter().map(|r| Solid { rect: r.rect, name: "rack" }).collect();
        for &(x, y) in &columns {
            solids.push(Solid {
                rect: Rect::new(x - 0.2, y - 0.2, x + 0.2, y + 0.2),
                name: "column",
            });
        }
        for p in &props {
            if let Some((hx, hy, name)) = prop_footprint(p.kind) {
                let (s, c) = p.yaw.sin_cos();
                let (ex, ey) = (hx * c.abs() + hy * s.abs(), hx * s.abs() + hy * c.abs());
                solids
                    .push(Solid { rect: Rect::new(p.x - ex, p.y - ey, p.x + ex, p.y + ey), name });
            }
        }
        // Office partition: two glass walls with a door gap, and the dock bollards above.
        solids.push(Solid { rect: Rect::new(-8.08, 5.4, -7.92, 8.0), name: "office partition" });
        solids.push(Solid { rect: Rect::new(-8.08, 3.5, -7.92, 4.5), name: "office partition" });
        solids.push(Solid { rect: Rect::new(-12.0, 3.42, -8.0, 3.58), name: "office partition" });

        let mut lamps = Vec::new();
        for row in [-5.5, 0.0, 5.5] {
            for k in 0..8 {
                lamps.push((-10.5 + 3.0 * k as f32, row));
            }
        }
        let trusses = (1..8).map(|k| -12.0 + 3.0 * k as f32).collect();
        Self { racks, props, docks, solids, lamps, trusses, columns, office, packing, aisle: 2.0 }
    }

    /// First solid the footprint at this pose overlaps, or the hall edge.
    pub fn collision(&self, x: f32, y: f32, yaw: f32) -> Option<&'static str> {
        let half = FOOTPRINT;
        let (s, c) = yaw.sin_cos();
        let (ex, ey) = (half.0 * c.abs() + half.1 * s.abs(), half.0 * s.abs() + half.1 * c.abs());
        if x.abs() + ex > HALL.0 / 2.0 - 0.1 || y.abs() + ey > HALL.1 / 2.0 - 0.1 {
            return Some("hall wall");
        }
        self.solids.iter().find(|s| s.rect.hits_box(x, y, half, yaw)).map(|s| s.name)
    }
}

/// Half extents of what a prop occupies, and its name for the reset message.
fn prop_footprint(kind: PropKind) -> Option<(f32, f32, &'static str)> {
    Some(match kind {
        PropKind::BoxPallet | PropKind::CratePallet | PropKind::DrumPallet => {
            (0.62, 0.52, "pallet")
        }
        PropKind::Barrel | PropKind::Barrel03 => (0.33, 0.33, "drum"),
        PropKind::ToolCart => (0.65, 0.4, "tool cart"),
        PropKind::ToolChest => (0.35, 0.2, "tool chest"),
        PropKind::HandTruck => (0.3, 0.4, "hand truck"),
        PropKind::WoodenCrate => (0.42, 0.42, "crate"),
        PropKind::PlasticContainer => (0.35, 0.32, "container"),
        PropKind::Table => (1.1, 0.45, "packing table"),
        PropKind::Desk => (0.8, 0.4, "desk"),
        PropKind::Shelf => (0.25, 0.9, "shelf"),
        PropKind::Bollard => (0.12, 0.12, "bollard"),
        PropKind::Ladder | PropKind::Extinguisher => return None,
    })
}

/// The demo floor: surfaces of the hall plus the puddles the demo route crosses.
pub fn showcase_floor(layout: &Layout, time: f32) -> Floor {
    let mut floor = Floor::uniform(HALL.0, HALL.1, Surface::Concrete);
    // Polished strip in the aisle.
    floor.fill_rect(1.0, 0.0, 3.5, layout.aisle, Surface::Polished);
    let o = layout.office;
    floor.fill_rect(
        o.centre().0,
        o.centre().1,
        o.size().0 / 2.0,
        o.size().1 / 2.0,
        Surface::Carpet,
    );
    let p = layout.packing;
    floor.fill_rect(p.centre().0, p.centre().1, p.size().0 / 2.0, p.size().1 / 2.0, Surface::Tile);
    for (x, y, r) in PUDDLES {
        floor.spill(x, y, r, time);
    }
    floor
}

/// Puddles on the demo route: centre and radius.
pub const PUDDLES: [(f32, f32, f32); 4] =
    [(0.0, -1.2, 1.3), (1.3, -0.6, 1.0), (0.4, 0.3, 0.7), (2.9, 1.4, 0.5)];

/// Where the wet-floor sign stands.
pub const SIGN_AT: (f32, f32, f32) = (-1.8, -0.5, -1.1);

/// A random mixed floor for key N.
pub fn random_floor(seed: u64) -> Floor {
    Floor::random(HALL.0, HALL.1, seed)
}

/// Seeded generator for placing things.
pub fn rng(seed: u64) -> Rng {
    Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x1234_5678)
}
