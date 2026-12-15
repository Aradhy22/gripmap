//! The floor: a grid of surface types, plus water that spills and dries.

use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Surface {
    Concrete,
    Tile,
    Polished,
    Carpet,
}

/// What a wheel feels at one point on the floor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contact {
    /// Friction coefficient of soft rubber on the dry and on the fully wet floor.
    pub mu_dry: f32,
    pub mu_wet: f32,
    /// 0 dry, 1 fully wet.
    pub wetness: f32,
    /// Rolling-resistance coefficient the floor adds to the tyre's own.
    pub rolling: f32,
}

impl Contact {
    /// Friction coefficient of soft rubber at the current wetness.
    pub fn mu(&self) -> f32 {
        self.mu_dry + (self.mu_wet - self.mu_dry) * self.wetness
    }
}

impl Surface {
    pub const ALL: [Surface; 4] =
        [Surface::Concrete, Surface::Tile, Surface::Polished, Surface::Carpet];

    /// (dry mu, fully wet mu, extra rolling resistance).
    ///
    /// The mu values describe soft rubber and are typical magnitudes, not
    /// measurements; the tyre's factors scale them. Training will randomise
    /// around them.
    fn properties(self) -> (f32, f32, f32) {
        match self {
            Surface::Concrete => (0.80, 0.50, 0.003),
            Surface::Tile => (0.60, 0.20, 0.002),
            Surface::Polished => (0.40, 0.10, 0.001),
            Surface::Carpet => (0.90, 0.65, 0.04),
        }
    }
}

/// One 5 cm cell, 12 bytes. Squeezing it to 8 (wetness as a `u16`) was tried
/// and made no measurable difference to speed, so wetness stays exact.
#[derive(Clone, Copy, Debug)]
struct Cell {
    surface: Surface,
    /// Wetness (0..=1) at the moment `wet_at`. Drying is evaluated on read, so
    /// the grid never has to be swept.
    wet: f32,
    wet_at: f32,
}

#[derive(Clone, Debug)]
pub struct Floor {
    cells: Vec<Cell>,
    nx: usize,
    ny: usize,
    cell_size: f32,
    /// Width and height in metres, kept so that lookups do not recompute them.
    width: f32,
    height: f32,
    /// (dry mu, wet mu, extra rolling) per surface, with the world's grip scale.
    props: [(f32, f32, f32); 4],
    /// Time constant of drying, seconds.
    pub drying_time: f32,
}

impl Floor {
    /// A uniform floor of `width` x `height` metres, centred on the origin.
    pub fn uniform(width: f32, height: f32, surface: Surface) -> Self {
        let cell_size = 0.05;
        let nx = (width / cell_size).round().max(1.0) as usize;
        let ny = (height / cell_size).round().max(1.0) as usize;
        let cell = Cell { surface, wet: 0.0, wet_at: 0.0 };
        Self {
            cells: vec![cell; nx * ny],
            nx,
            ny,
            cell_size,
            width: nx as f32 * cell_size,
            height: ny as f32 * cell_size,
            props: Surface::ALL.map(Surface::properties),
            drying_time: 120.0,
        }
    }

    /// A random mixed floor. The same seed always gives the same floor.
    pub fn random(width: f32, height: f32, seed: u64) -> Self {
        Self::random_with(width, height, seed, true)
    }

    /// [`Floor::random`], with or without the puddles it pours at time zero. The surface
    /// patches are the same either way.
    pub fn random_with(width: f32, height: f32, seed: u64, puddles: bool) -> Self {
        let mut rng = Rng::new(seed);
        let mut floor = Self::uniform(width, height, Surface::Concrete);
        let patches = (width * height / 12.0).ceil() as usize;
        for i in 0..patches {
            let surface = Surface::ALL[1 + i % 3];
            let x = rng.range(-0.5, 0.5) * width;
            let y = rng.range(-0.5, 0.5) * height;
            let (hx, hy) = (rng.range(0.5, 1.5), rng.range(0.5, 1.5));
            floor.fill_rect(x, y, hx, hy, surface);
        }
        for _ in 0..if puddles { patches / 2 } else { 0 } {
            let x = rng.range(-0.5, 0.5) * width;
            let y = rng.range(-0.5, 0.5) * height;
            floor.spill(x, y, rng.range(0.4, 1.0), 0.0);
        }
        floor
    }

    pub fn size(&self) -> (f32, f32) {
        (self.width, self.height)
    }

    /// Scale the grip of one surface (all tyres, dry and wet), for example
    /// by 0.9 to make this world's concrete a little slicker.
    pub fn set_grip_scale(&mut self, surface: Surface, scale: f32) {
        let (dry, wet, rolling) = surface.properties();
        self.props[surface as usize] = (dry * scale, wet * scale, rolling);
    }

    /// Grid resolution, `(columns along x, rows along y)`.
    pub fn resolution(&self) -> (usize, usize) {
        (self.nx, self.ny)
    }

    pub fn cell_centre(&self, ix: usize, iy: usize) -> (f32, f32) {
        let (w, h) = self.size();
        ((ix as f32 + 0.5) * self.cell_size - w / 2.0, (iy as f32 + 0.5) * self.cell_size - h / 2.0)
    }

    /// Index of the cell under a point. Points off the map use the nearest edge.
    fn index(&self, x: f32, y: f32) -> usize {
        let (w, h) = (self.width, self.height);
        // Float-to-int casts saturate, so negatives land on 0.
        let ix = (((x + w / 2.0) / self.cell_size) as usize).min(self.nx - 1);
        let iy = (((y + h / 2.0) / self.cell_size) as usize).min(self.ny - 1);
        iy * self.nx + ix
    }

    pub fn surface(&self, x: f32, y: f32) -> Surface {
        self.cells[self.index(x, y)].surface
    }

    pub fn wetness(&self, x: f32, y: f32, time: f32) -> f32 {
        self.wetness_of(&self.cells[self.index(x, y)], time)
    }

    fn wetness_of(&self, cell: &Cell, time: f32) -> f32 {
        if cell.wet == 0.0 {
            return 0.0;
        }
        cell.wet * (-(time - cell.wet_at).max(0.0) / self.drying_time).exp()
    }

    pub fn contact(&self, x: f32, y: f32, time: f32) -> Contact {
        let cell = &self.cells[self.index(x, y)];
        let (dry, wet, rolling) = self.props[cell.surface as usize];
        Contact { mu_dry: dry, mu_wet: wet, wetness: self.wetness_of(cell, time), rolling }
    }

    /// Lay a rectangle of `surface` with half-extents `hx`, `hy`.
    pub fn fill_rect(&mut self, x: f32, y: f32, hx: f32, hy: f32, surface: Surface) {
        self.for_cells((x - hx, y - hy, x + hx, y + hy), |cx, cy, cell| {
            if (cx - x).abs() <= hx && (cy - y).abs() <= hy {
                cell.surface = surface;
            }
        });
    }

    /// Pour water in a circle: fully wet in the middle, tapering at the rim.
    pub fn spill(&mut self, x: f32, y: f32, radius: f32, time: f32) {
        let drying_time = self.drying_time;
        self.for_cells((x - radius, y - radius, x + radius, y + radius), |cx, cy, cell| {
            let d = (cx - x).hypot(cy - y) / radius;
            if d < 1.0 {
                let remaining = cell.wet * (-(time - cell.wet_at).max(0.0) / drying_time).exp();
                let added = ((1.0 - d) / 0.2).min(1.0);
                cell.wet = remaining.max(added);
                cell.wet_at = time;
            }
        });
    }

    /// Visit the cells whose centres can lie in the rectangle, and no others.
    fn for_cells(
        &mut self,
        (x0, y0, x1, y1): (f32, f32, f32, f32),
        mut f: impl FnMut(f32, f32, &mut Cell),
    ) {
        let range = |lo: f32, hi: f32, size: f32, n: usize| {
            // The cells whose centres can lie in `lo..hi`; the exact test of
            // the callers drops the ones just outside.
            let first = ((lo + size / 2.0) / self.cell_size - 0.5).floor();
            let last = ((hi + size / 2.0) / self.cell_size - 0.5).ceil();
            (first.max(0.0) as usize, (last.max(0.0) as usize).min(n - 1))
        };
        let (ix0, ix1) = range(x0, x1, self.width, self.nx);
        let (iy0, iy1) = range(y0, y1, self.height, self.ny);
        for iy in iy0..=iy1 {
            for ix in ix0..=ix1 {
                let (cx, cy) = self.cell_centre(ix, iy);
                f(cx, cy, &mut self.cells[iy * self.nx + ix]);
            }
        }
    }
}
