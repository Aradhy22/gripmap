//! Trace the last steps of the first trip of a robot that ended in a given kind of incident.
//!     trace WORLD ROBOT_IN_WORLD KIND(Goal|OffRoute|...)
use gripmap_task::rules::*;
use gripmap_task::*;
use std::collections::VecDeque;

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let (w, r): (usize, usize) = (a[0].parse().unwrap(), a[1].parse().unwrap());
    let kind = &a[2];
    let mut cfg = TaskConfig::validation(96, 10);
    cfg.first_world = 5000;
    cfg.threads = 16;
    let mut env = TaskEnv::new(cfg);
    let mut d = BlindRules::new(A_PARAMS);
    let i = w * 10 + r;
    let mut acts = vec![0.0f32; env.len() * ACTIONS];
    let mut ring: VecDeque<String> = VecDeque::new();
    for step in 0..40000 {
        d.act(&env, &mut acts);
        env.step(&acts);
        let v = env.view(i);
        let (world, k) = env.world_of(i);
        let rb = world.robot(k);
        let extra = format!(
            " clr {:.2} slip {:.2} cur {:.1?} load {:.0?} mu {:.2}",
            world.hall().clearance(rb.x, rb.y),
            rb.wheels.iter().map(|w| w.slip_speed()).fold(0.0, f32::max),
            v.current,
            rb.wheels.iter().map(|w| w.load).collect::<Vec<_>>(),
            rb.wheels[0].mu
        );
        ring.push_back(extra.clone() + &format!(
            "{step} s {:.2}/{:.2} lat {:+.2} v {:.2} vcmd {:.2} act {:+.2} {:+.2} yaw_rate {:+.2} stop {} wheels {:.2}",
            v.s, v.length, v.lateral, v.v, v.vcmd, acts[2 * i], acts[2 * i + 1], v.yaw_rate, env.obs()[i * OBS + o::STOP], v.wheel_speed[0]
        ));
        let last = ring.pop_back().unwrap();
        ring.push_back(last.replacen(&extra, "", 1) + &extra);
        if ring.len() > 50 {
            ring.pop_front();
        }
        if let Some(t) =
            env.trips().iter().find(|t| t.robot == i && format!("{:?}", t.incident) == *kind)
        {
            println!("{t:?}");
            for l in &ring {
                println!("{l}");
            }
            return;
        }
    }
}
