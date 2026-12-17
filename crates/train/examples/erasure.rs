#![allow(clippy::needless_range_loop)]
//! Does a calm pass erase the warning of a robot that slid? (docs/MAP_FIX.md, step 1 and the
//! choice of the fix.) Robots are driven by a policy (E: its own map; D: no map) and the maps of
//! many variants (each its own parameters and hindsight sensor) are fed passively by the same
//! drives. Per variant:
//!  * erasure: a robot enters a cell that the map flags (P > 0.5) and that is truly slippery
//!    (soft rubber grip below 0.3 at the cell centre); the robot is calm if in the window from
//!    2 s before to 2 s after it did not brake harder than `--brake` (1.0 m/s2, over 0.3 s), turn faster than `--turn` (0.5 rad/s),
//!    stand in a protective stop and drove at 0.3 m/s or more. Erased = no longer flagged 5 s
//!    later while the cell is still slippery. The same for non-calm passes, for flagged cells that
//!    had dried, and for flagged slippery cells that no robot came near (the fade alone);
//!  * misses: slippery stretches coming into view (first slippery point of the 12 ahead, 5 m) that
//!    the map does not flag; how many of them were flagged earlier in the same wet episode of the
//!    cell and lost, and how many of those after a calm pass that erased it;
//!  * skill of the map as in `map_quality` (12 route points ahead, share of the log loss of the
//!    best constant removed; after 200 s).
//!
//!   erasure --driver FILE --c C [--split train|validation] [--worlds 64] [--steps 4500] [--group 10]
//!           [--first-world N] --variants "NAME:params[@HIND.bin];..."
use gripmap_task::model::{MappedDriver, Model};
use gripmap_task::shared_map::*;
use gripmap_task::*;

#[derive(Default, Clone)]
struct Q {
    a: [f64; 2],
    b: [f64; 2],
    c: [f64; 2],
    ctrl: [f64; 2],
    entries: f64,
    misses: f64,
    lost: f64,
    erased: f64,
    /// Misses lost after any pass that erased the cell, calm or not.
    erased_any: f64,
    /// Misses never flagged in the episode: no robot near since it became wet; only within the
    /// last 3 s (no report can have arrived); earlier than that.
    unvisited: f64,
    recent: f64,
    seen: f64,
    n: f64,
    y: f64,
    ll: f64,
}

struct Ev {
    t_check: f32,
    w: usize,
    robot: usize,
    cell: usize,
    flagged0: bool,
    slick0: bool,
}
struct Ctl {
    t_check: f32,
    t0: f32,
    w: usize,
    cell: usize,
}

struct Var {
    name: String,
    maps: SharedMaps,
    /// per world: bits per cell: 1 episode active, 2 flagged in episode, 4 erased by a calm pass, 8 by any pass
    state: Vec<Vec<u8>>,
    ev: Vec<Ev>,
    ctl: Vec<Ctl>,
    q: Q,
}

fn const_ll(rate: f64) -> f64 {
    let r = rate.clamp(1e-6, 1.0 - 1e-6);
    -(r * r.ln() + (1.0 - r) * (1.0 - r).ln())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let get = |k: &str, d: &str| -> String {
        a.iter().position(|x| x == k).map_or(d.to_string(), |p| a[p + 1].clone())
    };
    let threads: usize = get("--threads", "12").parse().unwrap();
    let worlds: usize = get("--worlds", "64").parse().unwrap();
    let steps: usize = get("--steps", "4500").parse().unwrap();
    let c: f32 = get("--c", "0.5").parse().unwrap();
    let group: usize = get("--group", "10").parse().unwrap();
    let brake_max: f32 = get("--brake", "1.0").parse().unwrap();
    let turn_max: f32 = get("--turn", "0.5").parse().unwrap();
    let model = Model::load(get("--driver", "")).unwrap();
    let mut cfg = match get("--split", "train").as_str() {
        "validation" => TaskConfig::validation(worlds, 10),
        _ => TaskConfig {
            worlds,
            base_seed: get("--seed", "9100").parse().unwrap(),
            ..TaskConfig::default()
        },
    };
    cfg.threads = threads;
    cfg.extra.window = model.window();
    let mut env = TaskEnv::new(cfg);
    env.set_caution(Some(c));
    let mut mapped = None;
    let mut plain: Option<Box<dyn Driver>> = None;
    match &model {
        Model::Mapped(m) => {
            let mut d = MappedDriver::new(m.clone(), threads);
            d.config.groups = Groups::Size(group);
            mapped = Some(d);
        }
        m => plain = Some(m.driver(threads)),
    }
    let mut vars: Vec<Var> = vec![];
    let mut hinds: std::collections::HashMap<String, (Hindsight, f32)> = Default::default();
    for part in get("--variants", "").split(';').filter(|s| !s.is_empty()) {
        let (name, rest) = part.split_once(':').unwrap_or((part, ""));
        let (params, hind_path) =
            rest.split_once('@').unwrap_or((rest, "models/hindsight_sensor.bin"));
        let (hind, base) = hinds
            .entry(hind_path.to_string())
            .or_insert_with(|| Hindsight::load(hind_path).unwrap())
            .clone();
        let mut p = MapParams::parse(params).unwrap();
        if !params.contains("base=") {
            p.base = base;
        }
        let mc = MapConfig { params: p, groups: Groups::Size(group), ..MapConfig::default() };
        vars.push(Var {
            name: name.into(),
            maps: SharedMaps::new(mc, hind, threads),
            state: vec![],
            ev: vec![],
            ctl: vec![],
            q: Q::default(),
        });
    }
    let n = env.len();
    let per = env.robots_per_world();
    let width = env.obs_size();
    let mut acts = vec![0.0f32; n * ACTIONS];
    // robot histories: (speed, yaw rate, in protective stop), last 100 steps
    let mut hist = vec![[(0.0f32, 0.0f32, false); 100]; n];
    let mut prev_cell: Vec<Option<usize>> = vec![None; n];
    let mut prev_slick = vec![false; n];
    let mut last_ev: Vec<Vec<f32>> = vec![];
    let mut truth_cells: Vec<Vec<bool>> = vec![];
    // first time in the present wet episode that a robot was in the cell or next to it
    let mut first_visit: Vec<Vec<f32>> = vec![];
    for step in 0..steps {
        match (&mut mapped, &mut plain) {
            (Some(d), _) => gripmap_task::Driver::act(d, &env, &mut acts),
            (_, Some(d)) => d.act(&env, &mut acts),
            _ => unreachable!(),
        }
        for v in vars.iter_mut() {
            v.maps.update(&env);
            if v.state.is_empty() {
                v.state = v.maps.worlds.iter().map(|w| vec![0u8; w.n_cells()]).collect();
            }
        }
        if last_ev.is_empty() {
            last_ev = vars[0].maps.worlds.iter().map(|w| vec![-1e9f32; w.n_cells()]).collect();
            truth_cells = vars[0].maps.worlds.iter().map(|w| vec![false; w.n_cells()]).collect();
            first_visit =
                vars[0].maps.worlds.iter().map(|w| vec![f32::INFINITY; w.n_cells()]).collect();
        }
        let time = env.time() as f32;
        // histories and cell entries
        let mut entered: Vec<(usize, usize, usize)> = vec![];
        for i in 0..n {
            let (world, k) = env.world_of(i);
            let (vx, wz) = {
                let pv = &env.privileged()[i * PRIVILEGED..(i + 1) * PRIVILEGED];
                (pv[p::VELOCITY] * 1.5, pv[p::VELOCITY + 2] * 2.0)
            };
            let ps = env.obs()[i * width + o::STOP] > 0.5;
            let h = &mut hist[i];
            h.rotate_right(1);
            h[0] = (vx, wz, ps);
            let r = world.robot(k);
            let w = i / per;
            let cell = vars[0].maps.worlds[w].cell_index(r.x, r.y);
            if let Some(cl) = cell {
                last_ev[w][cl] = time;
                if prev_cell[i] != Some(cl) {
                    entered.push((i, w, cl));
                }
            }
            prev_cell[i] = cell;
        }
        let truth = |w: usize, cl: usize, t: f32, vars: &Vec<Var>| -> bool {
            let (x, y) = vars[0].maps.worlds[w].cell_centre(cl);
            env.world_of(w * per).0.floor().contact(x, y, t).mu() < 0.3
        };
        for &(i, w, cl) in &entered {
            let slick0 = truth(w, cl, time, &vars);
            let (cx, cy) = vars[0].maps.worlds[w].cell_centre(cl);
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let (x, y) = (cx + dx as f32 * CELL, cy + dy as f32 * CELL);
                    if let Some(c2) = vars[0].maps.worlds[w].cell_index(x, y)
                        && first_visit[w][c2].is_infinite()
                        && truth(w, c2, time, &vars)
                    {
                        first_visit[w][c2] = time;
                    }
                }
            }
            for v in vars.iter_mut() {
                let g = v.maps.worlds[w].group_of(i % per);
                let fl = v.maps.worlds[w].belief(g, cx, cy, time).0 > 0.5;
                v.ev.push(Ev { t_check: time + 5.0, w, robot: i, cell: cl, flagged0: fl, slick0 });
            }
        }
        // checks that fall due
        for v in vars.iter_mut() {
            let mut k = 0;
            while k < v.ev.len() {
                if v.ev[k].t_check > time + 1e-3 {
                    k += 1;
                    continue;
                }
                let e = v.ev.swap_remove(k);
                if !e.flagged0 {
                    continue;
                }
                let h = &hist[e.robot];
                // window from 2 s before to 2 s after the entry (50 steps ago): steps 30 to 70 back
                let mut calm = true;
                let mut mean_v = 0.0;
                for s in 30..=70 {
                    let (vx, wz, ps) = h[s];
                    mean_v += vx / 41.0;
                    if wz.abs() > turn_max || ps {
                        calm = false;
                    }
                    // deceleration over 0.3 s
                    if s + 3 <= 99 && (h[s + 3].0 - vx) / 0.3 > brake_max {
                        calm = false;
                    }
                }
                calm &= mean_v >= 0.3;
                let (cx, cy) = v.maps.worlds[e.w].cell_centre(e.cell);
                let g = v.maps.worlds[e.w].group_of(e.robot % per);
                let still_flagged = v.maps.worlds[e.w].belief(g, cx, cy, time).0 > 0.5;
                let slick5 = env.world_of(e.w * per).0.floor().contact(cx, cy, time).mu() < 0.3;
                let tgt = if e.slick0 {
                    if !slick5 {
                        continue;
                    }
                    if calm { &mut v.q.a } else { &mut v.q.b }
                } else if calm {
                    &mut v.q.c
                } else {
                    continue;
                };
                tgt[0] += 1.0;
                tgt[1] += !still_flagged as u8 as f64;
                if e.slick0 && !still_flagged {
                    v.state[e.w][e.cell] |= if calm { 4 | 8 } else { 8 };
                }
            }
            let mut k = 0;
            while k < v.ctl.len() {
                if v.ctl[k].t_check > time + 1e-3 {
                    k += 1;
                    continue;
                }
                let e = v.ctl.swap_remove(k);
                let mw = &v.maps.worlds[e.w];
                let (cx, cy) = mw.cell_centre(e.cell);
                let (x0, y0) = (cx, cy);
                // nobody came within two cells
                let mut near = false;
                for dy in -2i32..=2 {
                    for dx in -2i32..=2 {
                        if let Some(cl) =
                            mw.cell_index(x0 + dx as f32 * CELL, y0 + dy as f32 * CELL)
                            && last_ev[e.w][cl] > e.t0
                        {
                            near = true;
                        }
                    }
                }
                if near {
                    continue;
                }
                if env.world_of(e.w * per).0.floor().contact(cx, cy, time).mu() >= 0.3 {
                    continue;
                }
                let g = 0;
                v.q.ctrl[0] += 1.0;
                v.q.ctrl[1] += (mw.belief(g, cx, cy, time).0 <= 0.5) as u8 as f64;
            }
        }
        // sampling of the whole map every 2 s: wet episodes, flags, controls
        if step % 20 == 0 {
            for w in 0..worlds {
                let nc = vars[0].maps.worlds[w].n_cells();
                for cl in 0..nc {
                    truth_cells[w][cl] = truth(w, cl, time, &vars);
                    if !truth_cells[w][cl] {
                        first_visit[w][cl] = f32::INFINITY;
                    }
                }
            }
            for v in vars.iter_mut() {
                for w in 0..worlds {
                    let mw = &v.maps.worlds[w];
                    for cl in 0..mw.n_cells() {
                        let (cx, cy) = mw.cell_centre(cl);
                        let st = &mut v.state[w][cl];
                        if truth_cells[w][cl] {
                            if *st & 1 == 0 {
                                *st = 1;
                            }
                            // group 0 of the world stands for the groups of the world
                            if mw.belief(0, cx, cy, time).0 > 0.5 {
                                *st |= 2;
                                if v.ctl.len() < 4_000_000 {
                                    v.ctl.push(Ctl { t_check: time + 5.0, t0: time, w, cell: cl });
                                }
                            }
                        } else {
                            *st = 0;
                        }
                    }
                }
            }
        }
        // misses and skill
        if step % 5 == 0 {
            for i in 0..n {
                let rv = env.view(i);
                let (world, _) = env.world_of(i);
                let w = i / per;
                let len = rv.length;
                let s0 = rv.s.clamp(0.0, len);
                let mut pts = [[(0.0f32, 0.0f32); 3]; 12];
                let mut truth12 = [false; 12];
                for (j, ds) in PREVIEW_S.iter().enumerate() {
                    let (q, _) = rv.route.at(s0 + ds);
                    let idx =
                        (((s0 + ds).min(len) / DS).round() as usize).min(rv.route.p.len() - 1);
                    let nrm = rv.route.normal(idx);
                    for (l, d) in [0.0f32, 0.25, -0.25].iter().enumerate() {
                        pts[j][l] = (q.0 + nrm.0 * d, q.1 + nrm.1 * d);
                    }
                    truth12[j] =
                        pts[j].iter().any(|p| world.floor().contact(p.0, p.1, time).mu() < 0.3);
                }
                let now_slick = truth12.iter().any(|&x| x);
                let entry = now_slick && !prev_slick[i];
                prev_slick[i] = now_slick;
                for v in vars.iter_mut() {
                    let mw = &v.maps.worlds[w];
                    let g = mw.group_of(i % per);
                    let mut first: Option<(f32, usize)> = None;
                    for j in 0..12 {
                        let mut best = 0.0f32;
                        for p in pts[j] {
                            best = best.max(mw.belief(g, p.0, p.1, time).0);
                        }
                        if time >= 200.0 {
                            let pc = best.clamp(1e-4, 1.0 - 1e-4) as f64;
                            let y = truth12[j] as u8 as f64;
                            v.q.n += 1.0;
                            v.q.y += y;
                            v.q.ll -= y * pc.ln() + (1.0 - y) * (1.0 - pc).ln();
                        }
                        if truth12[j] && first.is_none() {
                            first = Some((best, j));
                        }
                    }
                    if entry && time >= 200.0 {
                        let (p, j) = first.unwrap();
                        v.q.entries += 1.0;
                        if p <= 0.5 {
                            v.q.misses += 1.0;
                            if let Some(cl) = mw.cell_index(pts[j][0].0, pts[j][0].1) {
                                let st = v.state[w][cl];
                                if st & 1 != 0 && st & 2 != 0 {
                                    v.q.lost += 1.0;
                                    if st & 4 != 0 {
                                        v.q.erased += 1.0;
                                    }
                                    if st & 8 != 0 {
                                        v.q.erased_any += 1.0;
                                    }
                                } else if first_visit[w][cl].is_infinite() {
                                    v.q.unvisited += 1.0;
                                } else if time - first_visit[w][cl] < 3.0 {
                                    v.q.recent += 1.0;
                                } else {
                                    v.q.seen += 1.0;
                                }
                            }
                        }
                    }
                }
            }
        }
        env.step(&acts);
    }
    let pc = |x: f64, n: f64| 100.0 * x / n.max(1.0);
    println!(
        "driver {} c {c} split {} worlds {worlds} steps {steps} group {group}",
        get("--driver", ""),
        get("--split", "train")
    );
    println!(
        "variant | skill | entries misses% | misses flagged earlier and lost% | .. of which after a calm pass that erased% | calm pass on flagged slippery cell: n erased% | not calm: n erased% | flagged cell already dry, calm pass: n unflagged% | control (nobody near): n unflagged%"
    );
    for v in &vars {
        let q = &v.q;
        let skill = 1.0 - (q.ll / q.n.max(1.0)) / const_ll(q.y / q.n.max(1.0));
        println!(
            "{} | {:.3} | {} {:.1} | {:.1} | {:.1} | {} {:.1} | {} {:.1} | {} {:.1} | {} {:.1}",
            v.name,
            skill,
            q.entries as u64,
            pc(q.misses, q.entries),
            pc(q.lost, q.misses),
            pc(q.erased, q.misses),
            q.a[0] as u64,
            pc(q.a[1], q.a[0]),
            q.b[0] as u64,
            pc(q.b[1], q.b[0]),
            q.c[0] as u64,
            pc(q.c[1], q.c[0]),
            q.ctrl[0] as u64,
            pc(q.ctrl[1], q.ctrl[0])
        );
        println!(
            "  misses by cause: lost after any pass that erased {:.1}%, lost otherwise {:.1}%; never flagged: no robot there yet {:.1}%, first robot less than 3 s ago {:.1}%, robot there earlier {:.1}%",
            pc(q.erased_any, q.misses),
            pc(q.lost - q.erased_any, q.misses),
            pc(q.unvisited, q.misses),
            pc(q.recent, q.misses),
            pc(q.seen, q.misses)
        );
    }
}
