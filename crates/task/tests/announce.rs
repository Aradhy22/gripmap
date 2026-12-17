//! Phase 6a: the announcements of mopped stretches (docs/PHASE6.md).

use gripmap_task::announce::*;
use gripmap_task::*;

fn env(worlds: usize) -> TaskEnv {
    TaskEnv::new(TaskConfig { worlds, ..TaskConfig::default() })
}

/// Run `steps` control steps with standing robots (mops are laid anyway); returns every mop
/// event of every world seen on the way.
fn run(env: &mut TaskEnv, a: &mut Announcer, steps: usize) -> Vec<Vec<MopEvent>> {
    let acts = vec![0.0f32; env.len() * ACTIONS];
    let mut all: Vec<Vec<MopEvent>> = vec![Vec::new(); env.worlds()];
    let mut note = |env: &TaskEnv| {
        for (w, v) in all.iter_mut().enumerate() {
            for m in env.mop_events(w) {
                if !v.contains(&m) {
                    v.push(m);
                }
            }
        }
    };
    a.update(env);
    note(env);
    for step in 0..steps {
        env.step(&acts);
        a.update(env);
        if step % 10 == 0 {
            note(env);
        }
    }
    all
}

#[test]
fn nothing_is_announced_at_share_zero_and_the_features_are_zero() {
    let mut e = env(4);
    let mut a = Announcer::new(AnnounceConfig { share: Share::Fixed(0.0), ..Default::default() });
    let _ = run(&mut e, &mut a, 600);
    assert!(a.worlds.iter().all(|w| w.delivered().is_empty() && w.made == 0));
    let mut f = [9.0f32; ANNOUNCE_FEATURES];
    for i in 0..e.len() {
        a.features(&e, i, &mut f);
        assert!(f.iter().all(|&x| x == 0.0));
    }
}

#[test]
fn area_delay_loss_and_position_error_are_as_specified() {
    // Without errors: the rectangle is the mop's, the message arrives 0.2 to 1 s after the mop.
    let mut e = env(8);
    let cfg = AnnounceConfig { pos_sigma: 0.0, loss: 0.0, ..Default::default() };
    let mut a = Announcer::new(cfg);
    let seen = run(&mut e, &mut a, 3000);
    let mut checked = 0;
    for (w, aw) in a.worlds.iter().enumerate() {
        let events = &seen[w];
        for (arrive, time, rect) in aw.delivered() {
            let m = events.iter().find(|m| m.time == time).expect("announced stretch exists");
            assert_eq!(rect, [m.x0, m.y0, m.x1, m.y1]);
            assert!(arrive >= time.max(0.0) + 0.2 - 1e-4 && arrive <= time.max(0.0) + 1.0 + 1e-4);
            checked += 1;
        }
        // every stretch that was seen is announced at share 1 without loss (those that have been
        // forgotten after 1800 s are gone from both)
        assert!(aw.delivered().len() <= events.len() && !aw.delivered().is_empty());
    }
    assert!(checked > 20);
    // With the specified errors: one error for the whole stretch (size kept), about 10 cm, 5% lost.
    let mut e = env(24);
    let mut a = Announcer::new(AnnounceConfig::default());
    let seen = run(&mut e, &mut a, 2000);
    let (mut n, mut s2, mut made, mut lost) = (0.0f64, 0.0f64, 0u64, 0u64);
    for (w, aw) in a.worlds.iter().enumerate() {
        made += aw.made;
        lost += aw.lost;
        let events = &seen[w];
        for (_, time, rect) in aw.delivered() {
            let m = events.iter().find(|m| m.time == time).unwrap();
            let (dx, dy) = (rect[0] - m.x0, rect[1] - m.y0);
            assert!((rect[2] - m.x1 - dx).abs() < 1e-4 && (rect[3] - m.y1 - dy).abs() < 1e-4);
            n += 2.0;
            s2 += (dx * dx + dy * dy) as f64;
        }
    }
    let sd = (s2 / n).sqrt();
    assert!((sd - 0.1).abs() < 0.03, "error {sd}");
    assert!(made > 200 && (lost as f64 / made as f64 - 0.05).abs() < 0.03, "{lost}/{made}");
}

#[test]
fn the_announced_stretches_of_half_the_share_are_among_those_of_all() {
    let sets = |share: f32| -> Vec<Vec<u32>> {
        let mut e = env(8);
        let mut a = Announcer::new(AnnounceConfig {
            share: Share::Fixed(share),
            loss: 0.0,
            ..Default::default()
        });
        let _ = run(&mut e, &mut a, 2000);
        a.worlds.iter().map(|w| w.delivered().iter().map(|d| d.1.to_bits()).collect()).collect()
    };
    let (half, all) = (sets(0.5), sets(1.0));
    let (mut nh, mut na) = (0, 0);
    for (h, a) in half.iter().zip(&all) {
        assert!(h.iter().all(|t| a.contains(t)));
        nh += h.len();
        na += a.len();
    }
    assert!(nh > 0 && nh < na, "{nh} of {na}");
}

#[test]
fn the_message_is_made_from_the_area_and_the_time_only() {
    // `MopEvent` has exactly these fields; `AnnWorld::update` gets nothing else.
    let ev = MopEvent { time: -5.0, x0: 1.0, y0: 2.0, x1: 3.0, y1: 4.0 };
    let MopEvent { time, x0, y0, x1, y1 } = ev;
    let mut w =
        AnnWorld::new(AnnounceConfig { pos_sigma: 0.0, ..Default::default() }, 1, (24.0, 16.0));
    w.update(2.0, &[ev]);
    let d = w.delivered();
    assert_eq!(d.len() + w.lost as usize, 1);
    if let Some((_, t, r)) = d.first() {
        assert_eq!((*t, *r), (time, [x0, y0, x1, y1]));
    }
    // the feature is the fading age of the stretch and nothing else
    let mut w = AnnWorld::new(
        AnnounceConfig { pos_sigma: 0.0, loss: 0.0, tau: 100.0, ..Default::default() },
        1,
        (24.0, 16.0),
    );
    w.update(2.0, &[ev]);
    let f = w.at(2.0, 3.0, 2.0);
    assert!((f - (-(2.0f32 + 5.0) / 100.0).exp()).abs() < 1e-6, "{f}");
    assert_eq!(w.at(9.0, 9.0, 2.0), 0.0);
    // not yet arrived before 0.2 s after the start of the run
    let mut w = AnnWorld::new(AnnounceConfig { loss: 0.0, ..Default::default() }, 1, (24.0, 16.0));
    w.update(0.1, &[ev]);
    assert!(w.delivered().is_empty());
}

#[test]
fn false_announcements_are_a_share_of_all_messages() {
    let mut e = env(24);
    let mut a = Announcer::new(AnnounceConfig {
        false_share: 0.1,
        loss: 0.0,
        pos_sigma: 0.0,
        ..Default::default()
    });
    let seen = run(&mut e, &mut a, 2000);
    let (mut total, mut real) = (0usize, 0usize);
    for (w, aw) in a.worlds.iter().enumerate() {
        let events = &seen[w];
        for (_, t, r) in aw.delivered() {
            total += 1;
            real += events.iter().any(|m| m.time == t && r == [m.x0, m.y0, m.x1, m.y1]) as usize;
        }
    }
    let share = 1.0 - real as f64 / total as f64;
    assert!(total > 300 && (share - 0.1).abs() < 0.04, "{share} of {total}");
}

#[test]
fn announcements_do_not_depend_on_the_number_of_threads_or_the_order() {
    let go = |threads: usize| -> Vec<u64> {
        let mut e = TaskEnv::new(TaskConfig { worlds: 6, threads, ..TaskConfig::default() });
        let mut a = Announcer::new(AnnounceConfig { share: Share::Random, ..Default::default() });
        let _ = run(&mut e, &mut a, 1500);
        a.worlds.iter().map(|w| w.checksum()).collect()
    };
    let one = go(1);
    assert_eq!(one, go(3));
    assert_eq!(one, go(8));
    assert!(
        one.iter()
            .any(|&c| c != AnnWorld::new(AnnounceConfig::default(), 1, (1.0, 1.0)).checksum())
    );
}
