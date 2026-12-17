//! The floor material and its textures, the floor markings and the planar reflection camera.
//!
//! One plane covers the hall. Its shader (`assets/shaders/floor.wesl`) reads
//!  - surface weights and wetness written from `gripmap_sim::Floor` (what is seen is what the
//!    physics uses),
//!  - the baked markings and the tyre marks,
//!  - the image of a second camera that looks at the hall mirrored in the floor.

use bevy::{
    asset::RenderAssetUsages,
    camera::{Exposure, Hdr, RenderTarget, visibility::RenderLayers},
    core_pipeline::tonemapping::{DebandDither, Tonemapping},
    image::{ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    light::GeneratedEnvironmentMapLight,
    math::{Mat3A, reflection_matrix},
    pbr::{ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::render_resource::{
        AsBindGroup, Extent3d, ShaderType, TextureDataOrder, TextureDimension, TextureFormat,
        TextureViewDescriptor, TextureViewDimension,
    },
    shader::ShaderRef,
};
use gripmap_sim::Surface;

use crate::layout::{self, HALL, Layout};
use crate::look::{MainCamera, Quality, SkyCube, render_scale};
use crate::sim::Sim;
use crate::textures;

/// Texture cell sizes, m.
const MARK_CELL: f32 = 0.01;
const RUBBER_CELL: f32 = 0.02;

#[derive(ShaderType, Clone, Debug)]
pub struct FloorParams {
    /// Hall size x, z, reflection on, spare.
    pub hall: Vec4,
}

#[derive(Asset, AsBindGroup, TypePath, Clone, Debug)]
pub struct FloorExt {
    #[uniform(100)]
    pub params: FloorParams,
    #[texture(101)]
    #[sampler(102)]
    pub surf: Handle<Image>,
    #[texture(103)]
    pub wet: Handle<Image>,
    #[texture(104)]
    pub marks: Handle<Image>,
    #[texture(105)]
    pub rubber: Handle<Image>,
    #[texture(106)]
    #[sampler(107)]
    pub reflection: Handle<Image>,
    #[texture(108, dimension = "2d_array")]
    #[sampler(111)]
    pub color: Handle<Image>,
    #[texture(109, dimension = "2d_array")]
    pub normal: Handle<Image>,
    #[texture(110, dimension = "2d_array")]
    pub arm: Handle<Image>,
}

impl MaterialExtension for FloorExt {
    fn fragment_shader() -> ShaderRef {
        "shaders/floor.wesl".into()
    }
}

pub(crate) type FloorMaterial = ExtendedMaterial<StandardMaterial, FloorExt>;

pub struct FloorPlugin;

impl Plugin for FloorPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(MaterialPlugin::<FloorMaterial>::default())
            .add_systems(Startup, spawn_floor)
            .add_systems(Update, (paint_floor, stamp_rubber, spawn_mirror, update_mirror).chain());
    }
}

#[derive(Resource)]
pub(crate) struct FloorImages {
    surf: Handle<Image>,
    wet: Handle<Image>,
    rubber: Handle<Image>,
    material: Handle<FloorMaterial>,
    painted_at: f32,
    stamped: u64,
    epoch: u32,
    /// CPU copy of the tyre marks.
    marks: Vec<u8>,
    rubber_dirty: bool,
}

/// Layer-major array of three textures of the same size.
fn texture_array(images: &mut Assets<Image>, maps: &[Handle<Image>]) -> Handle<Image> {
    let first = images.get(&maps[0]).expect("texture");
    let (w, h, levels) = (first.width(), first.height(), first.texture_descriptor.mip_level_count);
    let format = first.texture_descriptor.format;
    let mut data = Vec::new();
    for m in maps {
        let image = images.get(m).expect("texture");
        assert_eq!((image.width(), image.height()), (w, h), "texture sizes must match");
        data.extend_from_slice(image.data.as_ref().expect("data"));
    }
    let mut array = Image::new(
        Extent3d { width: w, height: h, depth_or_array_layers: maps.len() as u32 },
        TextureDimension::D2,
        data,
        format,
        RenderAssetUsages::RENDER_WORLD,
    );
    array.texture_descriptor.mip_level_count = levels;
    array.data_order = TextureDataOrder::LayerMajor;
    array.texture_view_descriptor =
        Some(TextureViewDescriptor { dimension: Some(TextureViewDimension::D2Array), ..default() });
    array.sampler = textures::repeat_sampler();
    images.add(array)
}

fn data_texture(width: u32, height: u32, format: TextureFormat, fill: &[u8]) -> Image {
    let mut image = Image::new_fill(
        Extent3d { width, height, depth_or_array_layers: 1 },
        TextureDimension::D2,
        fill,
        format,
        RenderAssetUsages::default(),
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        ..default()
    });
    image
}

fn spawn_floor(
    mut commands: Commands,
    sim: Res<Sim>,
    layout: Res<Layout>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<FloorMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let (nx, ny) = sim.floor().resolution();
    let surf =
        images.add(data_texture(nx as u32, ny as u32, TextureFormat::Rgba8Unorm, &[255, 0, 0, 0]));
    let wet = images.add(data_texture(nx as u32, ny as u32, TextureFormat::R8Unorm, &[0]));
    let (rx, ry) = ((HALL.0 / RUBBER_CELL) as u32, (HALL.1 / RUBBER_CELL) as u32);
    let rubber = images.add(data_texture(rx, ry, TextureFormat::R8Unorm, &[0]));
    let marks = images.add(bake_markings(&layout));

    let concrete = textures::load_set(&mut images, "concrete_floor_worn_001");
    let tile = textures::load_set(&mut images, "interior_tiles");
    let carpet = textures::load_set(&mut images, "dirty_carpet");
    let color = texture_array(&mut images, &[concrete.color, tile.color, carpet.color]);
    let normal = texture_array(&mut images, &[concrete.normal, tile.normal, carpet.normal]);
    let arm = texture_array(&mut images, &[concrete.arm, tile.arm, carpet.arm]);

    let fallback = images.add(Image::new_fill(
        Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        TextureDimension::D2,
        &[0; 8],
        TextureFormat::Rgba16Float,
        RenderAssetUsages::RENDER_WORLD,
    ));
    let material = materials.add(ExtendedMaterial {
        base: StandardMaterial { perceptual_roughness: 0.8, ..default() },
        extension: FloorExt {
            params: FloorParams { hall: Vec4::new(HALL.0, HALL.1, 0.0, 0.0) },
            surf: surf.clone(),
            wet: wet.clone(),
            marks,
            rubber: rubber.clone(),
            reflection: fallback,
            color,
            normal,
            arm,
        },
    });
    commands.spawn((
        Mesh3d(meshes.add(Plane3d::default().mesh().size(HALL.0, HALL.1))),
        MeshMaterial3d(material.clone()),
        // The floor is drawn by the main camera only: the reflection camera must not see it.
        RenderLayers::layer(1),
    ));
    commands.insert_resource(FloorImages {
        surf,
        wet,
        rubber,
        material,
        painted_at: -10.0,
        stamped: 0,
        epoch: 0,
        marks: vec![0; (rx * ry) as usize],
        rubber_dirty: false,
    });
}

/// Write surface weights and wetness from the sim's floor: once after a change, and once a
/// second while puddles dry.
fn paint_floor(
    mut sim: ResMut<Sim>,
    mut floor: ResMut<FloorImages>,
    mut images: ResMut<Assets<Image>>,
) {
    if !sim.floor_changed && (sim.time - floor.painted_at).abs() < 1.0 {
        return;
    }
    let changed = sim.floor_changed;
    sim.floor_changed = false;
    floor.painted_at = sim.time;
    let (nx, ny) = sim.floor().resolution();
    if changed && let Some(mut image) = images.get_mut(&floor.surf) {
        let Some(pixels) = image.data.as_mut() else { return };
        for iy in 0..ny {
            for ix in 0..nx {
                let (x, y) = sim.floor().cell_centre(ix, iy);
                let at = 4 * ((ny - 1 - iy) * nx + ix);
                let mut w = [0u8; 4];
                w[match sim.floor().surface(x, y) {
                    Surface::Concrete => 0,
                    Surface::Polished => 1,
                    Surface::Tile => 2,
                    Surface::Carpet => 3,
                }] = 255;
                pixels[at..at + 4].copy_from_slice(&w);
            }
        }
    }
    if let Some(mut image) = images.get_mut(&floor.wet) {
        let Some(pixels) = image.data.as_mut() else { return };
        for iy in 0..ny {
            for ix in 0..nx {
                let (x, y) = sim.floor().cell_centre(ix, iy);
                pixels[(ny - 1 - iy) * nx + ix] =
                    (255.0 * sim.floor().wetness(x, y, sim.floor_time())).clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Stamp new skid segments into the tyre-mark texture; clear it after a reset.
fn stamp_rubber(sim: Res<Sim>, mut floor: ResMut<FloorImages>, mut images: ResMut<Assets<Image>>) {
    if floor.epoch != sim.epoch {
        floor.epoch = sim.epoch;
        floor.stamped = sim.skid_serial;
        floor.marks.fill(0);
        floor.rubber_dirty = true;
    }
    let fresh = (sim.skid_serial - floor.stamped).min(sim.skids.len() as u64) as usize;
    floor.stamped = sim.skid_serial;
    let (rx, ry) = ((HALL.0 / RUBBER_CELL) as i32, (HALL.1 / RUBBER_CELL) as i32);
    for &(a, b) in sim.skids.iter().rev().take(fresh) {
        // Bevy x, z to image column and row.
        let to_px =
            |v: Vec3| ((v.x + HALL.0 / 2.0) / RUBBER_CELL, (v.z + HALL.1 / 2.0) / RUBBER_CELL);
        let (pa, pb) = (to_px(a), to_px(b));
        let steps = ((pb.0 - pa.0).hypot(pb.1 - pa.1).ceil() as i32).max(1);
        for s in 0..=steps {
            let t = s as f32 / steps as f32;
            let (cx, cy) = (pa.0 + (pb.0 - pa.0) * t, pa.1 + (pb.1 - pa.1) * t);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (x, y) = (cx as i32 + dx, cy as i32 + dy);
                    if x < 0 || y < 0 || x >= rx || y >= ry {
                        continue;
                    }
                    let falloff = if dx == 0 && dy == 0 { 40 } else { 12 };
                    let cell = &mut floor.marks[(y * rx + x) as usize];
                    *cell = cell.saturating_add(falloff);
                }
            }
        }
        floor.rubber_dirty = true;
    }
    if floor.rubber_dirty {
        floor.rubber_dirty = false;
        let marks = floor.marks.clone();
        if let Some(mut image) = images.get_mut(&floor.rubber) {
            image.data = Some(marks);
        }
    }
}

// ---------------------------------------------------------------- markings

struct Canvas {
    w: usize,
    h: usize,
    data: Vec<u8>,
}

impl Canvas {
    fn new() -> Self {
        let (w, h) = ((HALL.0 / MARK_CELL) as usize, (HALL.1 / MARK_CELL) as usize);
        Self { w, h, data: vec![0; w * h * 4] }
    }

    /// Fill the rectangle (sim axes) where `inside(x, y)` holds, with 3 x 3 coverage per pixel.
    fn fill(
        &mut self,
        x0: f32,
        y0: f32,
        x1: f32,
        y1: f32,
        color: [u8; 3],
        inside: &dyn Fn(f32, f32) -> bool,
    ) {
        let px = |x: f32| ((x + HALL.0 / 2.0) / MARK_CELL).floor() as i32;
        let py = |y: f32| ((HALL.1 / 2.0 - y) / MARK_CELL).floor() as i32;
        for row in (py(y1.max(y0)) - 1)..=(py(y0.min(y1)) + 1) {
            for col in (px(x0.min(x1)) - 1)..=(px(x1.max(x0)) + 1) {
                if row < 0 || col < 0 || row >= self.h as i32 || col >= self.w as i32 {
                    continue;
                }
                let mut hits = 0;
                for sy in 0..3 {
                    for sx in 0..3 {
                        let x = (col as f32 + (sx as f32 + 0.5) / 3.0) * MARK_CELL - HALL.0 / 2.0;
                        let y = HALL.1 / 2.0 - (row as f32 + (sy as f32 + 0.5) / 3.0) * MARK_CELL;
                        if x >= x0.min(x1)
                            && x <= x1.max(x0)
                            && y >= y0.min(y1)
                            && y <= y1.max(y0)
                            && inside(x, y)
                        {
                            hits += 1;
                        }
                    }
                }
                if hits > 0 {
                    let at = (row as usize * self.w + col as usize) * 4;
                    let old = self.data[at + 3] as f32 / 255.0;
                    let a = hits as f32 / 9.0;
                    let out = a + old * (1.0 - a);
                    for k in 0..3 {
                        let mixed = (color[k] as f32 * a
                            + self.data[at + k] as f32 * old * (1.0 - a))
                            / out;
                        self.data[at + k] = mixed as u8;
                    }
                    self.data[at + 3] = (out * 255.0) as u8;
                }
            }
        }
    }

    fn rect(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, color: [u8; 3]) {
        self.fill(x0, y0, x1, y1, color, &|_, _| true);
    }

    fn outline(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, t: f32, color: [u8; 3]) {
        self.rect(x0, y0, x1, y0 + t, color);
        self.rect(x0, y1 - t, x1, y1, color);
        self.rect(x0, y0, x0 + t, y1, color);
        self.rect(x1 - t, y0, x1, y1, color);
    }

    fn hatch(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, color: [u8; 3]) {
        self.fill(x0, y0, x1, y1, color, &|x, y| ((x + y) / 0.55).rem_euclid(1.0) < 0.42);
    }
}

fn bake_markings(layout: &Layout) -> Image {
    let mut c = Canvas::new();
    let yellow = [236, 190, 20];
    let white = [225, 225, 220];
    let red = [190, 30, 25];
    let a = layout.aisle;
    // Aisle edge lines, broken at the crossing.
    for side in [-1.0f32, 1.0] {
        let y = side * a;
        c.rect(-11.5, y - 0.05, -4.8, y + 0.05, yellow);
        c.rect(-2.7, y - 0.05, 8.4, y + 0.05, yellow);
    }
    // Pedestrian crossing: bars along the direction of travel.
    let mut y = -a + 0.1;
    while y < a - 0.2 {
        c.rect(-4.7, y, -2.8, y + 0.4, white);
        y += 0.8;
    }
    // Hatched keep-clear boxes in front of the docks, with a solid outline.
    for dock in &layout.docks {
        let (y0, y1) = (dock.y - dock.width / 2.0 - 0.2, dock.y + dock.width / 2.0 + 0.2);
        c.hatch(8.7, y0, 11.9, y1, yellow);
        c.outline(8.7, y0, 11.9, y1, 0.1, yellow);
    }
    // Walkway line round the packing corner and the office.
    let p = layout.packing;
    c.rect(p.x0 - 0.04, p.y0, p.x0 + 0.04, p.y1, yellow);
    c.rect(p.x0, p.y0 - 0.04, p.x1, p.y0 + 0.04, yellow);
    // Safety line along the rack fronts.
    for row in &layout.racks {
        c.rect(row.rect.x0, row.rect.y0 - 0.55, row.rect.x1, row.rect.y0 - 0.5, white);
        c.rect(row.rect.x0, row.rect.y1 + 0.5, row.rect.x1, row.rect.y1 + 0.55, white);
    }
    // Floor arrows along the aisle.
    for x in [-9.0f32, 7.0] {
        c.rect(x - 0.6, -0.05, x + 0.3, 0.05, white);
        c.fill(x + 0.2, -0.3, x + 0.8, 0.3, white, &|px, py| {
            (px - (x + 0.2)) < 0.6 * (1.0 - py.abs() / 0.3)
        });
    }
    // Fire extinguisher and aisle-end markers: red squares.
    for p in layout.props.iter().filter(|p| p.kind == layout::PropKind::Extinguisher) {
        c.outline(p.x - 0.3, p.y - 0.3, p.x + 0.3, p.y + 0.3, 0.05, red);
    }
    textures::from_rgba(c.w as u32, c.h as u32, c.data, true, textures::clamp_sampler())
}

// ------------------------------------------------------------- reflection

/// Overrides the size of the reflection image relative to the picture (film mode).
#[derive(Resource)]
pub struct ReflectionScale(pub f32);

#[derive(Component)]
pub(crate) struct MirrorCamera;

#[derive(Resource)]
pub(crate) struct Mirror {
    image: Option<Handle<Image>>,
    size: UVec2,
}

fn spawn_mirror(
    mut commands: Commands,
    sky: Option<Res<SkyCube>>,
    existing: Query<(), With<MirrorCamera>>,
) {
    let Some(sky) = sky else { return };
    if !existing.is_empty() {
        return;
    }
    commands.insert_resource(Mirror { image: None, size: UVec2::ZERO });
    if std::env::var("MIRRORDEPTH").is_ok() {
        commands.queue(|w: &mut World| {
            let mut q = w.query_filtered::<Entity, With<MirrorCamera>>();
            let ids: Vec<Entity> = q.iter(w).collect();
            for e in ids {
                w.entity_mut(e).insert(bevy::core_pipeline::prepass::DepthPrepass);
            }
        });
    }
    commands.spawn((
        MirrorCamera,
        Camera3d::default(),
        Camera { order: -1, invert_culling: true, is_active: false, ..default() },
        Hdr,
        Msaa::Off,
        Exposure { ev100: crate::look::ev100() },
        Tonemapping::None,
        DebandDither::Disabled,
        RenderLayers::from_layers(&[0, crate::environment::ROOF_LAYER]),
        GeneratedEnvironmentMapLight {
            environment_map: sky.0.clone(),
            intensity: crate::look::SKY_INTENSITY,
            rotation: Quat::from_rotation_y(0.4),
            ..default()
        },
        Transform::default(),
    ));
}

type MainView<'w, 's> = Single<
    'w,
    's,
    (&'static GlobalTransform, &'static Projection),
    (With<MainCamera>, Without<MirrorCamera>),
>;

/// Keep the mirror camera the main camera reflected in the floor, and its image the right size.
#[allow(clippy::too_many_arguments)] // Bevy system parameters, each one needed
pub(crate) fn update_mirror(
    mut commands: Commands,
    quality: Res<Quality>,
    reflection: Option<Res<ReflectionScale>>,
    windows: Query<&Window>,
    main: MainView,
    mut mirror_camera: Query<
        (Entity, &mut Camera, &mut Transform, &mut Projection),
        With<MirrorCamera>,
    >,
    mut mirror: Option<ResMut<Mirror>>,
    floor: Option<Res<FloorImages>>,
    mut materials: ResMut<Assets<FloorMaterial>>,
    mut images: ResMut<Assets<Image>>,
) {
    let (Some(mirror), Some(floor)) = (mirror.as_mut(), floor) else { return };
    let Ok((entity, mut camera, mut transform, mut projection)) = mirror_camera.single_mut() else {
        return;
    };
    let Some(window) = windows.iter().next() else { return };
    // Film mode draws the reflection at the full size of the picture.
    let scale = reflection.map_or(quality.reflection_scale(), |r| r.0);
    let on = scale > 0.0;
    camera.is_active = on;
    let want = UVec2::new(
        ((window.physical_width() as f32 * scale * render_scale(*quality)) as u32).max(64),
        ((window.physical_height() as f32 * scale * render_scale(*quality)) as u32).max(64),
    );
    if on && (mirror.image.is_none() || mirror.size != want) {
        let image =
            images.add(Image::new_target_texture(want.x, want.y, TextureFormat::Rgba16Float, None));
        mirror.image = Some(image.clone());
        mirror.size = want;
        commands.entity(entity).insert(RenderTarget::Image(image.clone().into()));
        if let Some(mut material) = materials.get_mut(&floor.material) {
            material.extension.reflection = image;
        }
    }
    if let Some(mut material) = materials.get_mut(&floor.material) {
        let flag = if on && mirror.image.is_some() { 1.0 } else { 0.0 };
        if material.extension.params.hall.z != flag {
            material.extension.params.hall.z = flag;
        }
    }
    let (main_transform, main_projection) = *main;
    let matrix = main_transform.to_matrix();
    *transform = Transform::from_matrix(Mat4::from_mat3a(reflection_matrix(Vec3::Y)) * matrix);
    // Clip everything below the floor.
    let Projection::Perspective(base) = main_projection else { return };
    let height = main_transform.translation().y.max(0.05);
    let view_from_world = main_transform.affine().matrix3.inverse();
    let normal = (view_from_world * Vec3::NEG_Y).normalize();
    *projection = Projection::Perspective(PerspectiveProjection {
        near_clip_plane: normal.extend(-height),
        ..base.clone()
    });
    let _ = Mat3A::IDENTITY;
}
