//! The hall: a rectangle with walls at its edges and axis-aligned solids
//! (racks, pallets, columns) inside it, centred on the origin.
//!
//! A uniform grid of 1 m cells lists which solids touch each cell, so that a
//! robot only ever looks at the few solids near it. Walls are four slabs just
//! outside the hall and live in the same grid.

use crate::rng::Rng;

/// Axis-aligned rectangle, m.
#[derive(Clone, Copy, Debug, PartialEq)]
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

    /// Distance from a point to the rectangle; zero inside.
    pub fn distance(&self, x: f32, y: f32) -> f32 {
        let dx = (self.x0 - x).max(x - self.x1).max(0.0);
        let dy = (self.y0 - y).max(y - self.y1).max(0.0);
        dx.hypot(dy)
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

/// Half extents of the robot footprint (covers, bumper and wheels), m.
pub const ROBOT_HALF: (f32, f32) = (0.38, 0.30);
/// Radius of the circle around the footprint, m.
pub const ROBOT_RADIUS: f32 = 0.4840;

const CELL: f32 = 1.0;
const WALL: f32 = 1.0;

/// Which obstacle: an index below `solids.len()` is a solid, then the four
/// walls (left, right, bottom, top).
pub type ObstacleId = u16;

#[derive(Clone, Debug)]
pub struct Hall {
    pub size: (f32, f32),
    pub solids: Vec<Rect>,
    walls: [Rect; 4],
    /// Grid of obstacle lists in compressed form.
    columns: usize,
    rows: usize,
    start: Vec<u32>,
    items: Vec<ObstacleId>,
}

impl Hall {
    pub fn new(size: (f32, f32), solids: Vec<Rect>) -> Self {
        assert!(solids.len() < 60_000);
        let (hw, hh) = (size.0 / 2.0, size.1 / 2.0);
        let walls = [
            Rect::new(-hw - WALL, -hh - WALL, -hw, hh + WALL),
            Rect::new(hw, -hh - WALL, hw + WALL, hh + WALL),
            Rect::new(-hw - WALL, -hh - WALL, hw + WALL, -hh),
            Rect::new(-hw - WALL, hh, hw + WALL, hh + WALL),
        ];
        let columns = ((size.0 + 2.0 * WALL) / CELL).ceil() as usize;
        let rows = ((size.1 + 2.0 * WALL) / CELL).ceil() as usize;
        let mut hall = Self { size, solids, walls, columns, rows, start: vec![], items: vec![] };
        let mut lists: Vec<Vec<ObstacleId>> = vec![Vec::new(); columns * rows];
        for id in 0..hall.obstacle_count() {
            let r = hall.obstacle(id);
            let ((ix0, iy0), (ix1, iy1)) = (hall.cell_of(r.x0, r.y0), hall.cell_of(r.x1, r.y1));
            for iy in iy0..=iy1 {
                for ix in ix0..=ix1 {
                    lists[iy * columns + ix].push(id);
                }
            }
        }
        for list in &lists {
            hall.start.push(hall.items.len() as u32);
            hall.items.extend_from_slice(list);
        }
        hall.start.push(hall.items.len() as u32);
        hall
    }

    /// A hall with nothing in it.
    pub fn empty(size: (f32, f32)) -> Self {
        Self::new(size, Vec::new())
    }

    pub fn obstacle_count(&self) -> ObstacleId {
        (self.solids.len() + 4) as ObstacleId
    }

    pub fn obstacle(&self, id: ObstacleId) -> Rect {
        let id = id as usize;
        if id < self.solids.len() { self.solids[id] } else { self.walls[id - self.solids.len()] }
    }

    pub fn is_wall(&self, id: ObstacleId) -> bool {
        id as usize >= self.solids.len()
    }

    fn cell_of(&self, x: f32, y: f32) -> (usize, usize) {
        let ix = ((x + self.size.0 / 2.0 + WALL) / CELL).max(0.0) as usize;
        let iy = ((y + self.size.1 / 2.0 + WALL) / CELL).max(0.0) as usize;
        (ix.min(self.columns - 1), iy.min(self.rows - 1))
    }

    /// Append to `out` the obstacles whose grid cells meet the box
    /// `[x0, x1] x [y0, y1]`, in ascending order and without repeats. `out` is
    /// cleared first. A few extra obstacles from the same cells may be listed.
    pub fn query(&self, x0: f32, y0: f32, x1: f32, y1: f32, out: &mut Vec<ObstacleId>) {
        out.clear();
        let ((ix0, iy0), (ix1, iy1)) = (self.cell_of(x0, y0), self.cell_of(x1, y1));
        for iy in iy0..=iy1 {
            for ix in ix0..=ix1 {
                let c = iy * self.columns + ix;
                out.extend_from_slice(
                    &self.items[self.start[c] as usize..self.start[c + 1] as usize],
                );
            }
        }
        out.sort_unstable();
        out.dedup();
    }

    /// Distance from a point to the nearest solid or wall.
    pub fn clearance(&self, x: f32, y: f32) -> f32 {
        (0..self.obstacle_count())
            .map(|id| self.obstacle(id).distance(x, y))
            .fold(f32::INFINITY, f32::min)
    }

    /// Whether a robot footprint at this pose, grown by `margin` all round,
    /// touches no solid and no wall.
    pub fn box_is_free(&self, x: f32, y: f32, yaw: f32, margin: f32) -> bool {
        let half = (ROBOT_HALF.0 + margin, ROBOT_HALF.1 + margin);
        let mut near = Vec::new();
        let r = ROBOT_RADIUS + margin;
        self.query(x - r, y - r, x + r, y + r, &mut near);
        near.iter().all(|&id| !self.obstacle(id).hits_box(x, y, half, yaw))
    }

    /// Whether all floor a disc of `radius` can reach is one connected region,
    /// tested on a 0.25 m grid with 8-neighbour steps.
    pub fn is_connected(&self, radius: f32) -> bool {
        let step = 0.25;
        let nx = (self.size.0 / step) as usize;
        let ny = (self.size.1 / step) as usize;
        let at = |ix: usize, iy: usize| {
            (
                -self.size.0 / 2.0 + (ix as f32 + 0.5) * step,
                -self.size.1 / 2.0 + (iy as f32 + 0.5) * step,
            )
        };
        let free: Vec<bool> = (0..nx * ny)
            .map(|i| {
                let (x, y) = at(i % nx, i / nx);
                self.clearance(x, y) >= radius
            })
            .collect();
        let Some(first) = free.iter().position(|&f| f) else { return false };
        let mut seen = vec![false; nx * ny];
        let mut stack = vec![first];
        seen[first] = true;
        while let Some(i) = stack.pop() {
            let (ix, iy) = ((i % nx) as isize, (i / nx) as isize);
            for (dx, dy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                let (jx, jy) = (ix + dx, iy + dy);
                if jx < 0 || jy < 0 || jx >= nx as isize || jy >= ny as isize {
                    continue;
                }
                let j = jy as usize * nx + jx as usize;
                if free[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        (0..nx * ny).all(|i| !free[i] || seen[i])
    }

    /// A random pose where the footprint, grown by `margin`, is free.
    pub fn random_free_pose(&self, rng: &mut Rng, margin: f32) -> (f32, f32, f32) {
        for _ in 0..10_000 {
            let x = rng.range(-0.5, 0.5) * self.size.0;
            let y = rng.range(-0.5, 0.5) * self.size.1;
            let yaw = rng.range(-std::f32::consts::PI, std::f32::consts::PI);
            if self.box_is_free(x, y, yaw, margin) {
                return (x, y, yaw);
            }
        }
        panic!("no free pose in the hall");
    }

    /// A training hall, 24 x 16 m: two to four rows of racks along x or y with
    /// aisles of at least 2.2 m, some loose pallets and columns, and all free
    /// space connected for a robot's footprint. The thinnest solid is a
    /// 0.4 m column. The same seed always gives the same hall.
    pub fn random(seed: u64) -> Self {
        const AISLE: f32 = 2.2;
        const DEPTH: f32 = 1.2;
        let mut rng = Rng::new(seed);
        let size = (24.0, 16.0);
        loop {
            let along_x = rng.unit() < 0.5;
            let rows = 2 + (rng.next_u64() % 3) as usize;
            let (across, along) = if along_x { (size.1, size.0) } else { (size.0, size.1) };
            // Gaps between the rows and the walls: every aisle at least 2.2 m,
            // the spare length shared at random.
            let spare = across - rows as f32 * DEPTH - (rows + 1) as f32 * AISLE;
            if spare < 0.0 {
                continue;
            }
            let shares: Vec<f32> = (0..=rows).map(|_| rng.unit() + 0.05).collect();
            let total: f32 = shares.iter().sum();
            let mut solids = Vec::new();
            let mut at = -across / 2.0;
            for share in shares.iter().take(rows) {
                at += AISLE + spare * share / total;
                // One or two bays in the row, with a cross aisle between.
                let room = along - 2.0 * AISLE;
                let length = room * rng.range(0.55, 1.0);
                let begin = -along / 2.0 + AISLE + (room - length) * rng.unit();
                let cut = rng.unit() < 0.35 && length > 3.0 * AISLE + 2.0;
                let mut push = |a0: f32, a1: f32| {
                    let rect = if along_x {
                        Rect::new(a0, at, a1, at + DEPTH)
                    } else {
                        Rect::new(at, a0, at + DEPTH, a1)
                    };
                    solids.push(rect);
                };
                if cut {
                    let gap_at = begin + length * rng.range(0.35, 0.65);
                    push(begin, gap_at - AISLE / 2.0);
                    push(gap_at + AISLE / 2.0, begin + length);
                } else {
                    push(begin, begin + length);
                }
                at += DEPTH;
            }
            for _ in 0..(3 + rng.next_u64() % 6) {
                let (a, b) = if rng.unit() < 0.5 { (1.2, 0.8) } else { (0.8, 1.2) };
                let x = rng.range(-0.5, 0.5) * (size.0 - 2.0);
                let y = rng.range(-0.5, 0.5) * (size.1 - 2.0);
                solids.push(Rect::new(x - a / 2.0, y - b / 2.0, x + a / 2.0, y + b / 2.0));
            }
            for _ in 0..(2 + rng.next_u64() % 5) {
                let x = rng.range(-0.5, 0.5) * (size.0 - 1.0);
                let y = rng.range(-0.5, 0.5) * (size.1 - 1.0);
                solids.push(Rect::new(x - 0.2, y - 0.2, x + 0.2, y + 0.2));
            }
            let hall = Self::new(size, solids);
            if hall.is_connected(ROBOT_RADIUS + 0.01) {
                return hall;
            }
        }
    }
}
