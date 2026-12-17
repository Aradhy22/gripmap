//! Tests that need to reach inside: constructed situations for the incident rules, the
//! observation against hand values, and the absence of a leak of the floor.

use super::*;
use gripmap_sim::rng::Rng;

fn config(varied: bool, known: bool) -> TaskConfig {
    TaskConfig {
        worlds: 1,
        robots_per_world: 3,
        split: Split::Test,
        varied,
        grip_known: known,
        ..TaskConfig::default()
    }
}

/// Make robot 0 follow a straight route along x from (-8, 0) to (8, 0), 16 m, and stand
/// at `(x, y)` facing along it, at rest.
fn straight(slot: &mut Slot, x: f32, y: f32) {
    let bot = &mut slot.bots[0];
    bot.route.build(&[(-8.0, 0.0), (8.0, 0.0)], 0);
    bot.length = bot.route.len();
    bot.trip_id += 1;
    bot.t0 = slot.world.time();
    bot.rest = 0;
    bot.touched = false;
    bot.stops.clear();
    bot.ps = 0;
    bot.ps_next = 0;
    bot.ps_hit = false;
    bot.vcmd = 0.0;
    bot.action = [0.0; 2];
    let r = slot.world.robot_mut(0);
    (r.x, r.y, r.yaw) = (x, y, 0.0);
    let at0 = (((x + 8.0).max(0.0) / DS) as usize).saturating_sub(2);
    let (at, s, lat, he) = track(&slot.bots[0].route, at0, slot.world.robot(0));
    let bot = &mut slot.bots[0];
    (bot.at, bot.s, bot.lateral, bot.heading_err) = (at, s, lat, he);
    bot.prog_prev = s.clamp(0.0, bot.length);
}

fn hold(slot: &mut Slot, steps: usize) {
    // Zero target speed: the robot stands.
    let actions: Vec<f32> = (0..3 * ACTIONS).map(|k| if k % 2 == 0 { -1.0 } else { 0.0 }).collect();
    for _ in 0..steps {
        slot.step(&actions);
        if slot.trips.iter().any(|t| t.robot == 0) {
            return;
        }
    }
}

#[test]
fn finishing_short_of_the_goal_is_not_an_incident() {
    let mut slot = Slot::new(&config(false, false), 0);
    straight(&mut slot, 7.8, 0.0);
    hold(&mut slot, 10);
    let t = slot.trips.iter().find(|t| t.robot == 0).expect("trip ended");
    assert_eq!(t.incident, Incident::None, "{t:?}");
    assert!((t.length - 16.0).abs() < 1e-3);
    assert_eq!(t.progress, t.length);
}

#[test]
fn stopping_beyond_the_goal_by_more_than_20_cm_is_an_incident() {
    for (beyond, kind) in [(0.15, Incident::None), (0.25, Incident::Goal)] {
        let mut slot = Slot::new(&config(false, false), 0);
        straight(&mut slot, 8.0 + beyond, 0.0);
        hold(&mut slot, 10);
        let t = slot.trips.iter().find(|t| t.robot == 0).expect("trip ended");
        assert_eq!(t.incident, kind, "beyond {beyond}: {t:?}");
        assert!((t.overshoot - beyond).abs() < 0.03, "{t:?}");
    }
}

#[test]
fn stopping_more_than_30_cm_short_is_an_incident() {
    for (short, kind) in [(0.2, Incident::None), (0.4, Incident::Goal)] {
        let mut slot = Slot::new(&config(false, false), 0);
        straight(&mut slot, 8.0 - short, 0.0);
        hold(&mut slot, 10);
        let t = slot.trips.iter().find(|t| t.robot == 0).expect("trip ended");
        assert_eq!(t.incident, kind, "short {short}: {t:?}");
    }
}

#[test]
fn leaving_the_route_by_more_than_30_cm_is_an_incident() {
    for (side, kind) in
        [(0.25, None), (0.35, Some(Incident::OffRoute)), (-0.35, Some(Incident::OffRoute))]
    {
        let mut slot = Slot::new(&config(false, false), 0);
        straight(&mut slot, 0.0, side);
        hold(&mut slot, 2);
        let got = slot.trips.iter().find(|t| t.robot == 0).map(|t| t.incident);
        assert_eq!(got, kind, "side {side}");
    }
}

#[test]
fn touching_a_solid_is_an_incident() {
    let mut slot = Slot::new(&config(false, false), 0);
    let solid = slot.world.hall().solids[0];
    let (cx, cy) = solid.centre();
    // Straight route through the middle of the solid, robot standing inside its edge.
    let bot = &mut slot.bots[0];
    bot.route.build(&[(cx - 5.0, cy), (cx + 5.0, cy)], 0);
    bot.length = bot.route.len();
    bot.touched = false;
    let r = slot.world.robot_mut(0);
    (r.x, r.y, r.yaw) = (solid.x0 - 0.3, cy, 0.0);
    hold(&mut slot, 3);
    let t = slot.trips.iter().find(|t| t.robot == 0).expect("trip ended");
    assert_eq!(t.incident, Incident::Touch, "{t:?}");
}

#[test]
fn running_out_of_time_is_an_incident_and_truncated() {
    let mut slot = Slot::new(&config(false, false), 0);
    straight(&mut slot, -8.0, 0.0);
    slot.bots[0].t0 = slot.world.time() - (TIME_FACTOR * 16.0) as f64 + 0.15;
    hold(&mut slot, 3);
    let t = slot.trips.iter().find(|t| t.robot == 0).expect("trip ended");
    assert_eq!(t.incident, Incident::Time, "{t:?}");
    assert!(slot.truncated[0] && slot.done[0]);
    // Only the time limit truncates.
    let mut slot = Slot::new(&config(false, false), 0);
    straight(&mut slot, 0.0, 0.4);
    hold(&mut slot, 2);
    assert!(slot.done[0] && !slot.truncated[0]);
}

#[test]
fn the_robot_at_rest_far_from_the_goal_does_not_end_the_trip() {
    let mut slot = Slot::new(&config(false, false), 0);
    straight(&mut slot, -8.0, 0.0);
    hold(&mut slot, 20);
    assert!(slot.trips.iter().all(|t| t.robot != 0));
}

fn fresh_obs(slot: &mut Slot, i: usize) -> (Vec<f32>, Vec<f32>) {
    slot.bots[i].noise = Rng::new(5);
    let (mut o, mut p) = (vec![0.0; OBS], vec![0.0; PRIVILEGED]);
    let c = slot.caution(i);
    let known = slot.grip_known;
    let extra = slot.extra;
    observe(&slot.world, i, &mut slot.bots[i], c, known, extra, &mut o, &mut p);
    (o, p)
}

#[test]
fn observation_on_the_route_has_hand_values() {
    let mut slot = Slot::new(&config(false, false), 0);
    straight(&mut slot, -3.0, 0.0);
    slot.fixed = Some(0.75);
    let (o, _) = fresh_obs(&mut slot, 0);
    for (k, ds) in PREVIEW_S.iter().enumerate() {
        assert!((o[k * 3] - ds / 5.0).abs() < 1e-3, "point {k}: x {}", o[k * 3]);
        assert!(o[k * 3 + 1].abs() < 1e-3, "point {k}: y {}", o[k * 3 + 1]);
        assert!(o[k * 3 + 2].abs() < 1e-3, "curvature");
    }
    // 13 m to go: / 10 clipped to 1; the near value saturates at 1 m.
    assert_eq!(o[o::GOAL], 1.0);
    assert_eq!(o[o::GOAL + 1], 1.0);
    assert!(o[o::ERROR].abs() < 1e-3 && o[o::ERROR + 1].abs() < 1e-3);
    assert!((o[o::CAUTION] - 0.5).abs() < 1e-6);
    assert_eq!(o[o::KNOWN], 0.0);
    assert!(o[o::GRIP..o::GRIP + 12].iter().all(|&g| g == 0.0));
    // 0.5 m from the goal: 0.05 and 0.5.
    straight(&mut slot, 7.5, 0.0);
    let (o, _) = fresh_obs(&mut slot, 0);
    assert!((o[o::GOAL] - 0.05).abs() < 1e-3 && (o[o::GOAL + 1] - 0.5).abs() < 1e-3);
    // The last preview points are clamped to the goal: 0.5 m ahead.
    assert!((o[11 * 3] - 0.5 / 5.0).abs() < 1e-3);
}

#[test]
fn left_and_right_have_the_right_signs() {
    let mut slot = Slot::new(&config(false, false), 0);
    // Robot 0.2 m to the left of the route (y positive, route along x, robot facing +x),
    // turned 0.3 rad to the left of it.
    straight(&mut slot, 0.0, 0.2);
    slot.world.robot_mut(0).yaw = 0.3;
    let at0 = slot.bots[0].at;
    let (at, s, lat, he) = track(&slot.bots[0].route, at0, slot.world.robot(0));
    let bot = &mut slot.bots[0];
    (bot.at, bot.s, bot.lateral, bot.heading_err) = (at, s, lat, he);
    let (o, _) = fresh_obs(&mut slot, 0);
    // The robot is left of the route: positive sideways error; heading error positive
    // (turned left).
    assert!((o[o::ERROR] - 0.2 / 0.3).abs() < 0.02, "lateral {}", o[o::ERROR]);
    assert!((o[o::ERROR + 1] - 0.3 / 1.5).abs() < 0.02, "heading {}", o[o::ERROR + 1]);
    // The route lies to the robot's right: negative y in the robot frame, more so far ahead.
    assert!(o[1] < 0.0 && o[3 * 11 + 1] < o[1], "route y {} {}", o[1], o[3 * 11 + 1]);
    // Hand value of the far point: 5 m along the route at y = 0, robot at (0, 0.2) yaw 0.3.
    let (dx, dy) = (5.0f32, -0.2f32);
    let (c, sn) = (0.3f32.cos(), 0.3f32.sin());
    assert!((o[3 * 11] - (c * dx + sn * dy) / 5.0).abs() < 2e-3);
    assert!((o[3 * 11 + 1] - (-sn * dx + c * dy) / 5.0).abs() < 2e-3);
}

#[test]
fn a_curve_to_the_left_has_positive_curvature() {
    let mut slot = Slot::new(&config(false, false), 0);
    let bot = &mut slot.bots[0];
    // Quarter circle of radius 2 m to the left, starting along +x.
    let raw: Vec<_> = (0..=30)
        .map(|i| {
            let a = i as f32 / 30.0 * std::f32::consts::FRAC_PI_2;
            (-2.0 + 2.0 * a.sin() + 0.0, 2.0 - 2.0 * a.cos() - 2.0)
        })
        .collect();
    bot.route.build(&raw, 0);
    bot.length = bot.route.len();
    let mid = bot.route.k[bot.route.k.len() / 2];
    assert!((mid - 0.5).abs() < 0.08, "curvature {mid}");
}

#[test]
fn grip_preview_is_at_the_right_place() {
    let mut slot = Slot::new(&config(false, true), 0);
    straight(&mut slot, -3.0, 0.0);
    // Make the floor along the route icy between 1.9 and 2.3 m ahead (x from -1.1 to -0.7),
    // wide enough to cover the lateral offsets.
    let t = slot.world.time() as f32;
    for k in 0..12 {
        slot.world.floor_mut().spill(-0.9 + 0.1 * (k as f32 - 5.5), 0.0, 0.5, t);
    }
    let (o, p) = fresh_obs(&mut slot, 0);
    let wet: Vec<usize> = (0..12)
        .filter(|&k| o[o::GRIP + k] < o[o::GRIP + 11] - 0.05 || o[o::GRIP + k] < o[o::GRIP] - 0.05)
        .collect();
    // The preview points 1.9 to 2.3 m ahead are 1.7 (index 4: 1.7 m is outside), 2.1 (5).
    assert!(wet.contains(&5), "wet points {wet:?}");
    assert!(!wet.contains(&0) && !wet.contains(&11), "wet points {wet:?}");
    assert_eq!(o[o::KNOWN], 1.0);
    // The critic always has the true values.
    for k in 0..12 {
        assert!((p[p::GRIP_AHEAD + k] - o[o::GRIP + k]).abs() < 1e-6);
    }
}

#[test]
fn drivers_without_grip_do_not_see_the_floor_ahead() {
    let mut slot = Slot::new(&config(true, false), 0);
    straight(&mut slot, -3.0, 0.0);
    let (before, _) = fresh_obs(&mut slot, 0);
    let t = slot.world.time() as f32;
    for k in 0..30 {
        slot.world.floor_mut().spill(-2.0 + 0.2 * k as f32, 0.0, 0.6, t);
    }
    let (after, p_after) = fresh_obs(&mut slot, 0);
    assert_eq!(before, after, "the observation changed with the floor ahead");
    // ... while the critic's does.
    let (_, p_before) = {
        let mut other = Slot::new(&config(true, false), 0);
        straight(&mut other, -3.0, 0.0);
        fresh_obs(&mut other, 0)
    };
    assert_ne!(
        p_before[p::GRIP_AHEAD..p::GRIP_AHEAD + 12],
        p_after[p::GRIP_AHEAD..p::GRIP_AHEAD + 12]
    );
}

#[test]
fn the_blind_rules_act_the_same_whatever_the_floor() {
    use crate::rules::BlindRules;
    // Two identical environments; in the second the floor ahead is made icy.
    let mut a = TaskEnv::new(TaskConfig {
        worlds: 1,
        robots_per_world: 4,
        varied: true,
        ..TaskConfig::default()
    });
    let mut b = TaskEnv::new(TaskConfig {
        worlds: 1,
        robots_per_world: 4,
        varied: true,
        ..TaskConfig::default()
    });
    for env in [&mut a, &mut b] {
        for slot in &mut env.slots {
            slot.mops = Mops::new(1, 100.0, 0.0, 0.0, (2.0, 3.0));
        }
    }
    for i in 0..4 {
        let route = &b.slots[0].bots[i].route;
        let pts: Vec<_> = route.p.iter().step_by(5).copied().collect();
        let t = b.slots[0].world.time() as f32;
        for q in pts {
            b.slots[0].world.floor_mut().spill(q.0, q.1, 0.5, t);
        }
    }
    let mut d1 = BlindRules::new(Default::default());
    let mut d2 = BlindRules::new(Default::default());
    let (mut x, mut y) = (vec![0.0; 8], vec![0.0; 8]);
    d1.act(&a, &mut x);
    d2.act(&b, &mut y);
    assert_eq!(x, y);
}

#[test]
fn the_return_of_a_trip_is_the_sum_of_its_rewards() {
    use crate::rules::BlindRules;
    let mut env =
        TaskEnv::new(TaskConfig { worlds: 2, robots_per_world: 3, ..TaskConfig::default() });
    let mut d = BlindRules::new(Default::default());
    let mut acts = vec![0.0; env.len() * ACTIONS];
    let mut sums = vec![0.0f32; env.len()];
    let mut starts = vec![0usize; env.len()];
    let mut checked = 0;
    for step in 0..1500 {
        d.act(&env, &mut acts);
        env.step(&acts);
        for (sum, r) in sums.iter_mut().zip(env.rewards()) {
            *sum += r;
        }
        for t in env.trips() {
            assert!((sums[t.robot] - t.ret).abs() < 1e-3, "{} vs {}", sums[t.robot], t.ret);
            if t.incident == Incident::None {
                // Time and speed: steps of 0.1 s, the trip ends 0.2 s after it came to rest.
                let steps = (step + 1 - starts[t.robot]) as f32;
                assert!((t.time - (steps - 3.0) * DT).abs() < 0.31, "{} vs {}", t.time, steps * DT);
                assert!((t.speed() - t.length / t.time).abs() < 1e-4);
            }
            sums[t.robot] = 0.0;
            starts[t.robot] = step + 1;
            checked += 1;
        }
    }
    assert!(checked > 10, "only {checked} trips");
}

// --- protective stops ----------------------------------------------------------------------

use crate::mop::{Mop, wet};
use gripmap_sim::Surface;

/// A slot on the dry nominal floor with a straight route from (-8, 0) to (8, 0), and a wet
/// strip of polished concrete (grip 0.1 for the nominal tyres) between `x0` and `x1`.
fn slippery(x0: f32, x1: f32) -> Slot {
    let mut slot = Slot::new(&config(false, false), 0);
    let floor = slot.world.floor_mut();
    floor.drying_time = 1e12;
    floor.fill_rect((x0 + x1) / 2.0, 0.0, (x1 - x0) / 2.0 + 0.5, 1.5, Surface::Polished);
    wet(floor, &Mop { time: 0.0, x0, y0: -1.2, x1, y1: 1.2 });
    straight(&mut slot, -6.0, 0.0);
    slot
}

/// The same, with a slippery strip made of polished concrete with half the grip (0.2 dry):
/// exact in width, for the places of the stops.
fn slick_strip(x0: f32, x1: f32) -> Slot {
    let mut slot = Slot::new(&config(false, false), 0);
    let floor = slot.world.floor_mut();
    floor.set_grip_scale(Surface::Polished, 0.5);
    floor.fill_rect((x0 + x1) / 2.0, 0.0, (x1 - x0) / 2.0, 1.5, Surface::Polished);
    straight(&mut slot, -6.0, 0.0);
    slot
}

fn speed_of(slot: &Slot) -> f32 {
    let (vx, vy) = slot.world.robot(0).velocity();
    vx.hypot(vy)
}

/// Drive at `v` along the route towards a stop at route position `at`; return how far the
/// robot went after the stop was triggered, its speed then, and the incident, if any.
fn brake_test(slot: &mut Slot, v: f32, at: f32) -> (f32, f32, Option<Incident>) {
    slot.world.robot_mut(0).set_velocity(v, 0.0, 0.0);
    slot.bots[0].vcmd = v;
    slot.bots[0].stops = vec![at];
    slot.bots[0].ps_next = 0;
    let go: Vec<f32> =
        (0..3 * ACTIONS).map(|k| if k % 2 == 0 { 2.0 * v / V_MAX - 1.0 } else { 0.0 }).collect();
    let mut at_trigger = 0.0;
    for _ in 0..60 {
        slot.step(&go);
        if let Some(t) = slot.trips.iter().find(|t| t.robot == 0) {
            return (t.stop_distance, at_trigger, Some(t.incident));
        }
        if slot.bots[0].ps == 1 && at_trigger == 0.0 {
            at_trigger = v;
        }
        if slot.bots[0].ps == 2 {
            return (slot.bots[0].ps_dist, at_trigger, None);
        }
    }
    panic!("the stop never came");
}

#[test]
fn the_stopping_distance_on_a_slippery_floor_is_that_of_sliding_friction() {
    let mut slot = slippery(-9.0, 9.0);
    // Hand calculation: v^2 / (2 mu g) with the grip of wet polished concrete (0.10, soft
    // rubber, unworn) at the load of one wheel.
    let params = slot.world.spec(0).params.clone();
    let load = params.body.mass * 9.81 / 4.0;
    let mu = params.tyre.sliding_mu(0.10, load);
    for v in [0.7f32, 1.0] {
        let mut slot2 = slippery(-9.0, 9.0);
        let (d, _, incident) = brake_test(&mut slot2, v, 4.0);
        let hand = v * v / (2.0 * mu * 9.81);
        assert!(
            (d - hand).abs() < 0.2 * hand + 0.03,
            "v {v}: stopped in {d:.3} m, hand calculation {hand:.3} m (mu {mu:.3})"
        );
        assert!(incident.is_none() || hand > 0.65, "{incident:?} for {hand}");
    }
    // Faster than 1.2 m/s cannot stop within 0.70 m on this floor: an incident.
    let (d, _, incident) = brake_test(&mut slot, 1.4, 4.0);
    assert_eq!(incident, Some(Incident::Stop), "{d}");
    assert!(d > STOP_DISTANCE, "{d}");
}

#[test]
fn on_a_dry_floor_a_stop_is_passed_and_driving_resumes_after_a_second() {
    let mut slot = Slot::new(&config(false, false), 0);
    straight(&mut slot, -6.0, 0.0);
    let (d, _, incident) = brake_test(&mut slot, 1.4, 4.0);
    assert_eq!(incident, None);
    assert!(d < 0.4, "{d}");
    // The driver is ignored while the stop is on, and the flag is set.
    assert_eq!(slot.bots[0].ps, 2);
    let (o, _) = fresh_obs(&mut slot, 0);
    assert_eq!(o[o::STOP], 1.0);
    let go: Vec<f32> = (0..3 * ACTIONS).map(|k| if k % 2 == 0 { 1.0 } else { 0.0 }).collect();
    let x0 = slot.world.robot(0).x;
    for _ in 0..8 {
        slot.step(&go);
    }
    assert!((slot.world.robot(0).x - x0).abs() < 0.05, "the robot moved during the hold");
    assert!(speed_of(&slot) < 0.03);
    // After a second it drives again, from rest.
    for _ in 0..8 {
        slot.step(&go);
    }
    assert_eq!(slot.bots[0].ps, 0);
    assert!(slot.world.robot(0).x - x0 > 0.2, "{}", slot.world.robot(0).x - x0);
    let (o, _) = fresh_obs(&mut slot, 0);
    assert_eq!(o[o::STOP], 0.0);
}

#[test]
fn a_stop_is_not_an_arrival() {
    // At rest 1 m from the goal, held by a protective stop: the trip does not end, not even
    // after the 3 steps at rest that end a trip otherwise.
    let mut slot = Slot::new(&config(false, false), 0);
    straight(&mut slot, 7.0, 0.0);
    slot.bots[0].ps = 2;
    slot.bots[0].stops = vec![14.9];
    let hold: Vec<f32> = (0..3 * ACTIONS).map(|k| if k % 2 == 0 { -1.0 } else { 0.0 }).collect();
    for _ in 0..8 {
        slot.step(&hold);
        assert!(slot.trips.iter().all(|t| t.robot != 0), "the stop ended the trip");
    }
    assert!(slot.bots[0].ps == 2);
}

#[test]
fn stops_lie_on_the_slippery_stretches_and_at_random() {
    // Slippery strip 0.5 to 3.5 m along x, route from x = -8: positions 8.5 to 11.5 m.
    let mut slot = slick_strip(0.5, 3.5);
    let (mut on_strip, mut other, mut runs) = (0, 0, 0);
    for _ in 0..600 {
        slot.plan_stops(0, 0.0);
        let stops = slot.bots[0].stops.clone();
        runs += 1;
        assert!(!stops.is_empty() && stops.len() <= 2, "{stops:?}");
        assert!(stops.windows(2).all(|w| w[1] - w[0] >= STOP_MERGE), "not merged: {stops:?}");
        assert!(
            stops.iter().all(|&s| (STOP_MARGIN - 1e-3..=16.0 - STOP_MARGIN + 1e-3).contains(&s)),
            "{stops:?}"
        );
        let strip = stops.iter().filter(|&&s| (8.4..11.6).contains(&s)).count();
        assert!(strip >= 1, "no stop on the slippery stretch: {stops:?}");
        on_strip += 1;
        other += (stops.len() > 1 || stops.iter().any(|&s| !(8.4..11.6).contains(&s))) as usize;
    }
    // One more stop with probability one half (less when it merges with the first).
    let share = other as f32 / runs as f32;
    assert!((0.4..0.6).contains(&share), "extra stops in {share} of the trips");
    assert_eq!(on_strip, runs);
    // Positions on the strip cover all of it.
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    for _ in 0..400 {
        slot.plan_stops(0, 0.0);
        for &s in &slot.bots[0].stops {
            if (8.4..11.6).contains(&s) {
                lo = lo.min(s);
                hi = hi.max(s);
            }
        }
    }
    assert!(lo < 8.8 && hi > 11.2, "{lo} {hi}");
}

#[test]
fn a_slippery_stretch_shorter_than_30_cm_gets_no_stop_of_its_own() {
    let mut slot = slick_strip(0.5, 0.7);
    let mut with_stop = 0;
    for _ in 0..400 {
        slot.plan_stops(0, 0.0);
        let stops = &slot.bots[0].stops;
        with_stop += !stops.is_empty() as usize;
        assert!(stops.len() <= 1);
    }
    // Only the random stop, in about half of the trips.
    assert!((120..280).contains(&with_stop), "{with_stop}");
    // A dry floor has the random stop only, too.
    let mut dry = Slot::new(&config(false, false), 0);
    straight(&mut dry, -6.0, 0.0);
    dry.plan_stops(0, 0.0);
    assert!(dry.bots[0].stops.len() <= 1);
}

#[test]
fn the_observation_does_not_tell_where_the_stops_are() {
    let mut slot = slick_strip(0.5, 3.5);
    slot.bots[0].stops = vec![9.0];
    let (a, pa) = fresh_obs(&mut slot, 0);
    slot.bots[0].stops = vec![3.0, 12.0];
    slot.bots[0].ps_next = 0;
    let (b, pb) = fresh_obs(&mut slot, 0);
    slot.bots[0].stops.clear();
    let (c, _) = fresh_obs(&mut slot, 0);
    assert_eq!(a, b, "the observation depends on the stops");
    assert_eq!(a, c);
    assert_eq!(a[o::STOP], 0.0);
    // The critic may know: the distance to the next one.
    assert_ne!(pa[p::NEXT_STOP], pb[p::NEXT_STOP]);
    assert_eq!(pa[p::NEXT_STOP], ((9.0 - slot.bots[0].s) / 10.0).clamp(0.0, 1.0));
}

/// A stage made from the first trip of a task world drives that trip exactly as the task
/// does: same robot, same floor, same route and stops, same poses at every step (until a
/// new stretch is mopped, which a stage never does).
#[test]
fn a_stage_drives_exactly_like_the_task() {
    let mut compared_worlds = 0;
    for w in 0..12 {
        let cfg = TaskConfig {
            worlds: 1,
            robots_per_world: 1,
            split: Split::Test,
            first_world: w,
            smoothing: (2, 2),
            ..TaskConfig::default()
        };
        let mut env = TaskEnv::new(cfg.clone());
        let stage = {
            let slot = &env.slots[0];
            let r = slot.world.robot(0);
            Stage {
                hall: slot.world.hall().clone(),
                floor: slot.world.floor().clone(),
                spec: slot.world.spec(0).clone(),
                start: (r.x, r.y, r.yaw),
                route: slot.bots[0].raw.clone(),
                passes: 2,
                stops: slot.bots[0].stops.clone(),
                seed: slot.seed,
                hold: 0.0,
                others: vec![],
            }
        };
        let mut staged = TaskEnv::stage(&stage, cfg);
        // The caution knob is drawn from the robot's own generator, which planning has used.
        env.set_caution(Some(0.5));
        staged.set_caution(Some(0.5));
        let mops = env.mops(0).len();
        let mut steps = 0;
        for k in 0..600 {
            let a = [0.3 + 0.2 * ((k / 20) % 3) as f32, 0.0];
            env.step(&a);
            staged.step(&a);
            if env.mops(0).len() != mops || env.done()[0] {
                break;
            }
            let (a, b) = (env.world_of(0).0.robot(0), staged.world_of(0).0.robot(0));
            assert!(
                a.x == b.x && a.y == b.y && a.yaw == b.yaw,
                "world {w} step {k}: ({}, {}, {}) against ({}, {}, {})",
                a.x,
                a.y,
                a.yaw,
                b.x,
                b.y,
                b.yaw
            );
            assert_eq!(env.obs(), staged.obs(), "world {w} step {k}");
            steps += 1;
        }
        compared_worlds += (steps >= 30) as usize;
    }
    assert!(compared_worlds >= 3, "only {compared_worlds} worlds were compared for 30 steps");
}

/// At the end of its trip a stage holds the robot at rest and does not start another.
#[test]
fn a_stage_does_not_start_a_second_trip() {
    let hall = Hall::empty((24.0, 16.0));
    let floor = Floor::uniform(24.0, 16.0, Surface::Concrete);
    let spec = nominal_spec(&mut Rng::new(3));
    let stage = Stage {
        hall,
        floor,
        spec,
        start: (-6.0, 0.0, 0.0),
        route: vec![(-6.0, 0.0), (-2.0, 0.0)],
        passes: 0,
        stops: vec![],
        seed: 5,
        hold: 0.0,
        others: vec![],
    };
    let mut env = TaskEnv::stage(&stage, TaskConfig::default());
    let mut ended = 0;
    for _ in 0..300 {
        env.step(&[0.0, 0.0]);
        ended += env.done()[0] as usize;
    }
    // A zero target speed never reaches the goal: only the time limit ends the trip, once.
    for _ in 0..1200 {
        env.step(&[0.5, 0.0]);
        ended += env.done()[0] as usize;
    }
    assert_eq!(ended, 1, "one trip, no more");
    let r = env.world_of(0).0.robot(0);
    assert!(r.x > -3.0 && r.x < -1.5, "the robot stands at the goal, at x = {}", r.x);
}

/// A second robot of a stage stands still until its time, then drives its own route; the first
/// robot is not changed by having company.
#[test]
fn a_second_robot_of_a_stage_waits_for_its_time() {
    let make = |others: Vec<StageRobot>| Stage {
        hall: Hall::empty((24.0, 16.0)),
        floor: Floor::uniform(24.0, 16.0, Surface::Concrete),
        spec: nominal_spec(&mut Rng::new(3)),
        start: (-8.0, 0.0, 0.0),
        route: vec![(-8.0, 0.0), (6.0, 0.0)],
        passes: 0,
        stops: vec![],
        seed: 7,
        hold: 0.0,
        others,
    };
    let second = StageRobot {
        spec: nominal_spec(&mut Rng::new(4)),
        start: (-10.0, 2.0, 0.0),
        route: vec![(-10.0, 2.0), (6.0, 2.0)],
        passes: 0,
        stops: vec![],
        hold: 2.0,
    };
    let mut alone = TaskEnv::stage(&make(vec![]), TaskConfig::default());
    let mut pair = TaskEnv::stage(&make(vec![second]), TaskConfig::default());
    assert_eq!(pair.len(), 2);
    for k in 0..40 {
        let a = [0.5, 0.0, 0.5, 0.0];
        alone.step(&a[..2]);
        pair.step(&a);
        let (w, _) = pair.world_of(0);
        let (x0, y0) = (w.robot(0).x, w.robot(0).y);
        let (x1, y1) = (w.robot(1).x, w.robot(1).y);
        let wa = alone.world_of(0).0.robot(0);
        assert_eq!((x0, y0), (wa.x, wa.y), "step {k}: company changed the first robot");
        if k < 19 {
            assert_eq!((x1, y1), (-10.0, 2.0), "step {k}: the second robot moved early");
        }
    }
    let x1 = pair.world_of(0).0.robot(1).x;
    assert!(x1 > -9.0, "the second robot has not set off after its time: x = {x1}");
}
