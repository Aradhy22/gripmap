//! Scripted traffic: routes, path following, giving way, and a fleet of 40 robots.

use gripmap_sim::hall::{Hall, Rect};
use gripmap_sim::rng::Rng;
use gripmap_sim::sensors::Imu;
use gripmap_sim::traffic::{BLOCKER_RADIUS, FleetStats, Traffic, plan};
use gripmap_sim::variety::RobotSpec;
use gripmap_sim::world::{World, WorldConfig};
use gripmap_sim::*;
use std::f32::consts::PI;

fn spec() -> RobotSpec {
    RobotSpec {
        params: RobotParams::fr1(),
        delay_steps: 30,
        charge: 1.0,
        imu: Imu::new(50.0, &mut Rng::new(1)),
    }
}

fn world_of(hall: Hall, poses: Vec<(f32, f32, f32)>) -> World {
    let floor = Floor::uniform(hall.size.0, hall.size.1, Surface::Concrete);
    World::from_parts(hall, floor, poses.iter().map(|_| spec()).collect(), Some(poses), 1)
}

/// 24 x 16 hall with one aisle 2.2 m wide along x, racks on both sides.
fn aisle_hall() -> Hall {
    Hall::new((24.0, 16.0), vec![Rect::new(-8.0, 1.1, 8.0, 2.3), Rect::new(-8.0, -2.3, 8.0, -1.1)])
}

fn dist_to_route(route: &[(f32, f32)], p: (f32, f32)) -> f32 {
    route
        .windows(2)
        .map(|w| {
            let (a, b) = (w[0], w[1]);
            let ab = (b.0 - a.0, b.1 - a.1);
            let l2 = (ab.0 * ab.0 + ab.1 * ab.1).max(1e-9);
            let t = (((p.0 - a.0) * ab.0 + (p.1 - a.1) * ab.1) / l2).clamp(0.0, 1.0);
            (p.0 - a.0 - t * ab.0).hypot(p.1 - a.1 - t * ab.1)
        })
        .fold(f32::INFINITY, f32::min)
}

#[test]
fn routes_connect_and_keep_clearance_on_100_halls() {
    let mut rng = Rng::new(5);
    for seed in 0..100u64 {
        let hall = Hall::random(seed);
        let mut planner = gripmap_sim::Planner::new(&hall);
        let mut route = Vec::new();
        for _ in 0..4 {
            let mut point = || loop {
                let p = (rng.range(-0.5, 0.5) * hall.size.0, rng.range(-0.5, 0.5) * hall.size.1);
                if hall.clearance(p.0, p.1) >= 0.8 {
                    return p;
                }
            };
            let (start, goal) = (point(), point());
            assert!(
                planner.plan_into(&hall, start, goal, &[], &mut route),
                "hall {seed}: no route"
            );
            assert_eq!(route[0], start);
            assert_eq!(*route.last().unwrap(), goal);
            for w in route.windows(2) {
                let len = (w[1].0 - w[0].0).hypot(w[1].1 - w[0].1);
                let n = (len / 0.1).ceil().max(1.0) as usize;
                for k in 0..=n {
                    let t = k as f32 / n as f32;
                    let p = (w[0].0 + t * (w[1].0 - w[0].0), w[0].1 + t * (w[1].1 - w[0].1));
                    let c = hall.clearance(p.0, p.1);
                    assert!(c >= 0.45, "hall {seed}: clearance {c} at {p:?}");
                }
            }
        }
    }
}

#[test]
fn unreachable_goals_give_none() {
    let hall = aisle_hall();
    // Inside a rack, outside the hall.
    assert!(plan(&hall, (-10.0, 0.0), (0.0, 1.7), &[]).is_none());
    assert!(plan(&hall, (-10.0, 0.0), (30.0, 0.0), &[]).is_none());
    assert!(plan(&hall, (-10.0, 0.0), (10.0, 0.0), &[]).is_some());
    // A closed room, and a wall across the hall.
    let room = Hall::new(
        (20.0, 14.0),
        vec![
            Rect::new(-2.5, -2.5, 2.5, -2.0),
            Rect::new(-2.5, 2.0, 2.5, 2.5),
            Rect::new(-2.5, -2.5, -2.0, 2.5),
            Rect::new(2.0, -2.5, 2.5, 2.5),
        ],
    );
    assert!(plan(&room, (-8.0, 0.0), (0.0, 0.0), &[]).is_none());
    assert!(plan(&room, (-8.0, 0.0), (8.0, 0.0), &[]).is_some());
    let split = Hall::new((20.0, 14.0), vec![Rect::new(-0.3, -7.0, 0.3, 7.0)]);
    assert!(plan(&split, (-8.0, 0.0), (8.0, 0.0), &[]).is_none());
    // A goal that another robot stands on, and a corridor that one robot shuts.
    let blocker = (10.0, 0.0, BLOCKER_RADIUS);
    assert!(plan(&hall, (-10.0, 0.0), (10.0, 0.0), &[blocker]).is_none());
    let narrow = Hall::new(
        (20.0, 14.0),
        vec![Rect::new(-3.0, 1.0, 3.0, 7.0), Rect::new(-3.0, -7.0, 3.0, -1.0)],
    );
    assert!(plan(&narrow, (-8.0, 0.0), (8.0, 0.0), &[]).is_some());
    assert!(plan(&narrow, (-8.0, 0.0), (8.0, 0.0), &[(0.0, 0.0, BLOCKER_RADIUS)]).is_none());
}

#[test]
fn path_following_stays_within_30_cm_on_dry_concrete() {
    let hall = Hall::random(3);
    let pose = hall.random_free_pose(&mut Rng::new(2), 0.3);
    let mut world = world_of(hall, vec![pose]);
    let mut traffic = Traffic::new(&world, 9);
    let (mut worst, mut since_new, mut last_goal) = (0.0f32, 0.0f32, (0.0, 0.0));
    let mut moved = 0.0;
    for _ in 0..(120.0 / CONTROL_STEP) as usize {
        let commands = traffic.commands(&world).to_vec();
        if traffic.goal(0) != last_goal {
            last_goal = traffic.goal(0);
            since_new = 0.0;
        }
        world.step(&commands);
        since_new += CONTROL_STEP;
        let r = world.robot(0);
        let speed = r.velocity().0.abs();
        moved += speed * CONTROL_STEP;
        // Not while turning to a new route.
        if since_new > 1.0 && !traffic.route(0).is_empty() {
            worst = worst.max(dist_to_route(traffic.route(0), (r.x, r.y)));
        }
    }
    assert!(moved > 60.0, "drove only {moved} m");
    assert!(traffic.goals_reached() >= 2, "goals {}", traffic.goals_reached());
    assert!(worst < 0.3, "worst distance from the route {worst}");
    assert_eq!(world.contacts().len(), 0);
}

fn reached(traffic: &Traffic, robot: usize) -> bool {
    traffic.robot_goals(robot) >= 1
}

#[test]
fn head_on_in_an_aisle() {
    let mut world = world_of(aisle_hall(), vec![(-7.0, 0.0, 0.0), (7.0, 0.0, PI)]);
    let mut traffic = Traffic::new(&world, 1);
    assert!(traffic.set_goal(&world, 0, (7.0, 0.0)));
    assert!(traffic.set_goal(&world, 1, (-7.0, 0.0)));
    let mut peak = 0.0f32;
    for _ in 0..(40.0 / CONTROL_STEP) as usize {
        let commands = traffic.commands(&world).to_vec();
        world.step(&commands);
        for c in world.contacts() {
            peak = peak.max(c.peak_force);
        }
        if reached(&traffic, 0) && reached(&traffic, 1) {
            break;
        }
    }
    assert!(
        reached(&traffic, 0) && reached(&traffic, 1),
        "{} {}",
        traffic.robot_goals(0),
        traffic.robot_goals(1)
    );
    assert!(peak < 1500.0, "peak {peak}");
}

#[test]
fn crossing_in_open_floor() {
    let mut world = world_of(
        Hall::empty((20.0, 14.0)),
        vec![(-6.0, 0.0, 0.0), (0.0, -5.0, PI / 2.0), (6.0, 0.0, PI), (0.0, 5.0, -PI / 2.0)],
    );
    let mut traffic = Traffic::new(&world, 1);
    for (i, g) in [(6.0, 0.0), (0.0, 5.0), (-6.0, 0.0), (0.0, -5.0)].into_iter().enumerate() {
        assert!(traffic.set_goal(&world, i, g));
    }
    let mut peak = 0.0f32;
    for _ in 0..(50.0 / CONTROL_STEP) as usize {
        let commands = traffic.commands(&world).to_vec();
        world.step(&commands);
        for c in world.contacts() {
            peak = peak.max(c.peak_force);
        }
        if (0..4).all(|i| reached(&traffic, i)) {
            break;
        }
    }
    for i in 0..4 {
        assert!(reached(&traffic, i), "robot {i} did not reach its goal");
    }
    assert!(peak < 1500.0, "peak {peak}");
}

#[test]
fn dead_robot_in_the_way_is_driven_around() {
    // In the open, and in an aisle where the dead robot stands in the left lane.
    for (hall, dead) in [(Hall::empty((20.0, 14.0)), (0.0, 0.0)), (aisle_hall(), (0.0, 0.5))] {
        let mut world = world_of(hall, vec![(-7.0, 0.0, 0.0), (dead.0, dead.1, 1.0)]);
        world.robot_mut(1).battery.cut_off = true;
        let mut traffic = Traffic::new(&world, 1);
        assert!(traffic.set_goal(&world, 0, (7.0, 0.0)));
        let mut peak = 0.0f32;
        for _ in 0..(45.0 / CONTROL_STEP) as usize {
            let commands = traffic.commands(&world).to_vec();
            world.step(&commands);
            for c in world.contacts() {
                peak = peak.max(c.peak_force);
            }
            if reached(&traffic, 0) {
                break;
            }
        }
        assert!(reached(&traffic, 0), "did not get past the dead robot");
        assert!(peak < 1500.0, "peak {peak}");
    }
}

fn fleet_run(seed: u64, robots: usize, seconds: f32) -> (World, Traffic, FleetStats) {
    let mut world = World::new(WorldConfig {
        robots,
        seed,
        split: Split::Train,
        hall: None,
        robot_contacts: true,
        puddles: true,
    });
    let mut traffic = Traffic::new(&world, seed ^ 0x55);
    let mut stats = FleetStats::new(robots);
    for _ in 0..(seconds / CONTROL_STEP) as usize {
        let commands = traffic.commands(&world).to_vec();
        world.step(&commands);
        stats.observe(&world, &traffic);
    }
    (world, traffic, stats)
}

#[test]
fn determinism() {
    let a = fleet_run(11, 10, 20.0);
    let b = fleet_run(11, 10, 20.0);
    for i in 0..10 {
        let (ra, rb) = (a.0.robot(i), b.0.robot(i));
        assert_eq!(
            (ra.x.to_bits(), ra.y.to_bits(), ra.yaw.to_bits()),
            (rb.x.to_bits(), rb.y.to_bits(), rb.yaw.to_bits())
        );
        assert_eq!(a.1.goal(i), b.1.goal(i));
        assert_eq!(a.1.route(i), b.1.route(i));
    }
    let c = fleet_run(12, 10, 20.0);
    assert_ne!(a.1.goal(0), c.1.goal(0));
}

#[test]
fn fleet_of_40_robots_smoke() {
    let seconds = 90.0;
    let (_, traffic, stats) = fleet_run(21, 40, seconds);
    let per_minute = traffic.goals_reached() as f32 / (40.0 * seconds / 60.0);
    println!(
        "goals {per_minute:.2}/robot/min, speed {:.2}, blocked max {:.3}, contacts {:.1}/robot/min, peak {:.0} N",
        stats.mean_moving_speed(),
        stats.max_blocked_share,
        stats.contacts_per_robot_minute(),
        stats.peak_force
    );
    assert!(per_minute > 0.2, "goals per robot and minute {per_minute}");
    assert!(stats.mean_moving_speed() > 0.3);
    assert!(stats.max_blocked_share < 0.05);
    assert!(stats.contacts_per_robot_minute() < 25.0);
    assert!(stats.peak_force < 20_000.0);
}
