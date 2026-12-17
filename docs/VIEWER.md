# Viewer: look and structure

Goal: a screenshot should pass at first glance for a photo of a small, working
warehouse at night shift, with a real product-grade robot in it, under a calm
professional instrument overlay. Realism first, then readability of what the floor
does to the robot. The viewer never changes the physics.

Axes: sim (x forward, y left, z up) is Bevy (x, z, -y). Metres everywhere.

## Modules (crates/viewer/src)

| File | Holds |
|---|---|
| `main.rs` | App setup, command line, window |
| `sim.rs` | `Sim` resource: floor, drivers, ghost, demo script, fixed-step system, keys |
| `maplayer.rs` | The shared floor map as a layer on the floor (key L) |
| `film/` | Film mode and the stage: see `FILM.md` |
| `layout.rs` | Plain data: hall size, racks, objects, floor zones, puddles, obstacle rectangles |
| `environment.rs` | Building, racks, props, markings, lamps |
| `floor.rs` + `assets/shaders/floor.wgsl` | Floor material |
| `look.rs` | Camera, tone mapping, post-processing, quality levels |
| `robot_model.rs` | The FR-1 model and its animated parts |
| `hud/` | Overlay |

## Hall

24 x 16 m, 6 m high. Layout, robot starting at the left and driving along +x:

- **Main aisle**, 4 m wide, along x through the middle: worn polished concrete.
- **Pallet racks** along the two long walls: blue uprights with punched holes and
  diagonal braces, orange beams, three levels, wooden pallets with boxes, crates and
  drums. Built in code to real sizes (bay 2.7 m, depth 1.1 m, height 4.5 m).
- **Packing corner** at +x, +y: tiled floor, tool cart, tool chest, containers.
- **Office corner** at -x, +y: carpet, half-height glass partition.
- **Dock** at +x: two roller shutters, yellow and black bollards.
- **Walls**: painted lower band, corrugated metal above, steel columns, pipes or cable
  trays, distribution box, extinguisher, security camera, safety signs.
- **Ceiling**: dark steel trusses and rows of long LED high-bay lamps, which really
  light the hall and show as reflections in wet floor.
- **Floor markings**: worn yellow lane lines, a pedestrian crossing, hatched keep-clear
  boxes in front of the docks, rack location labels.
- **Wet areas** on the demo route, with the wet-floor sign beside them.

Nothing floats, intersects or repeats in an obvious pattern: vary rotation, size, tint
and fill with a seeded random generator. Dust, scuffs and slight disorder are wanted.

`layout.rs` lists every solid object as a rectangle; the simulated hall is built from them.
The demo route stays clear.

## Floor

One material for the whole hall, driven by a control texture written from the sim's
`Floor` (surface type and wetness per 5 cm cell), so that what is seen is exactly what the
physics uses. Photographic textures per surface, blended over a few centimetres.
Polished is the concrete with a smooth coating: low roughness, slightly darker.
Water: darker and more saturated ground, roughness near 0.03, flattened normals,
mirror-like reflections, an irregular edge and a thin darker damp rim. No flat blue.
Drying shrinks the film first, then leaves a fading damp patch.
Sliding tyres leave dark rubber marks on dry floor and break up the film on wet floor.

## Light and camera

Image-based light from `assets/hdri/empty_warehouse_01.hdr` at low strength, ceiling
lamps as the key light with soft shadows, ambient occlusion, reflections, gentle bloom,
filmic tone mapping, and anti-aliasing. Exposure like a real interior: bright enough to
read everything, whites not clipped. No vignette tricks, chromatic aberration, film
grain or lens dirt.

Cameras (key C cycles): chase, orbit (mouse drag and wheel), overhead plan, and a
low cinematic one. Smooth, never through walls or racks.

Quality levels, `--quality low|medium|high` and key F: high must hold 60 fps at the
window's default size on an RTX 4050 Laptop GPU; low must run on integrated graphics.

## Robot

FR-1 with the dimensions in `ROBOT.md`, looking like a commercial AMR: rounded cast and
sheet-metal covers in off-white and graphite with one safety-orange accent, visible
panel gaps and screws, black rubber bumper all round, aluminium deck with T-slot rails,
spinning lidar with dark glass band, front stereo camera, emergency stops on both
sides, status light strip, charging contacts, antenna, "FR-1" lettering and a warning
label. Wheels with hub, rim, screws and tread; the tread and colour differ per tyre type.
Gearboxes visible behind the wheels. Payload is strapped crates and boxes, by weight.

The light strip shows state: white idle, green driving, amber slipping, red when a
motor is over its continuous rating. The ghost is the same model in a thin translucent
blue-white hologram look, without shadow, clearly not a real object.

## Overlay

Quiet, dense, aligned; nothing decorative that carries no information. Inter for text,
JetBrains Mono for numbers. Dark glass panels (about 80% opaque, 10 px radius, 1 px light
border), 8 px spacing grid. Text at least 12 px, contrast at least 4.5:1. One accent
(orange, as on the robot); green, amber and red only for status, and always with a
second cue such as an icon, word or position.

- **Top bar**: robot name, mode (demo / manual), simulated time, frame rate, camera.
- **Left card, Motion**: commanded and actual speed and turn rate as paired bars,
  sideways speed, distance from the dry path as the headline number.
- **Right card, Drivetrain**: top view of the robot; each wheel coloured by slip, with
  an arrow for its tyre force and, beside it, current, motor load bar with a mark at
  100%, and temperature. Battery below: charge, voltage, current.
- **Bottom left, Floor**: grip under each wheel as a bar from 0 to 1 with surface name
  ("Polished, wet").
- **Bottom centre, history**: last 10 s of slip speed and highest motor load.
- **Bottom right, map**: plan of the hall coloured by grip with legend, robot, ghost
  and both paths.
- **Alerts**: one line under the top bar: sliding, overload, driver cutting power,
  battery cut-off, collision.
- **Keys**: a compact hint row; H shows the full list and hides it again.

## Shared floor map (phase 5)

`gripmap-viewer --stage d|e|e-own [--seed IDX]` runs two robots on the film's stage with trained drivers (D, E with
robots in groups of two, E-own with a group of one); the keys drive nothing, `[ ]` choose the robot and the dashboard
follows it. **L** switches the map layer on the floor: per 0.25 m cell the colour is the believed probability of
slippery floor (blue dry, amber to red slippery) and the opacity how much is known, so unreported places are clear and the
layer fades as the map forgets (60 s time constant of the fitted map). It reads the selected robot's group map
(`MappedDriver.maps`, made from reports only) and never the true floor. The dashboard (Drivetrain, Motion, grip
card) shows for E the sensor's chance of slippery floor and what the map says 3 m ahead; the small hall map then
shows the true grip, labelled as such, for comparison. Not available in demo and fleet modes (their drivers have no map).

Readouts change at most 10 times a second and have fixed width. Layout must hold from
1280 x 720 to 4K, follow the display scale, and never overlap.
