# Phase 4: can a robot feel the floor itself? (driver D)

Driver C sees only the present moment and gains 2% over the rules. D gets the same sensors plus
memory. The task, the score, the worlds and the training settings of phase 3 stay as they are
(`TASK.md`, frozen). Nothing is chosen on test worlds.

There are two things a robot could learn from its own past:
1. **This floor:** "it was slippery here a moment ago." Grip shows only when the tyres have to push:
   braking, accelerating, turning. Wet stretches are 1.6 to 3.6 m long, so this may come too late.
2. **This robot:** "my tyres are worn" or "I carry 30 kg." That holds for hours. C must drive as if it
   had the worst tyres; a robot that knows its own could drive faster everywhere.
Memory therefore lasts across the trips of one robot and is cleared only when the robot is replaced.

## Step 1: how much could self-knowledge bring at most?

Before building memory, train policies that are *given* the answer (one seed each, same settings):

| Policy | Extra input |
|---|---|
| H | true grip under the robot, now |
| R | the robot's true properties: tyre grip on wet and dry floor, payload, command delay |
| HR | both |

D can hardly beat HR. If HR is close to C, memory cannot help, and the report says so.
This needs an observation option in `crates/task` that leaves the default bit-identical.

## Step 2: the grip sensor

A small network estimates, from the last seconds of sensor readings only, the floor's grip
under the robot (for soft rubber, so that it means the same for every robot) and how sure it is.
Trained by supervision on recorded drives of C and A, tested on validation worlds.

Report error and calibration, overall and by what the robot is doing: steady straight driving,
turning, accelerating, braking, protective stop; and how long after entering a slick stretch
it notices. Compare with always guessing the average. It must also say "don't know" when nothing
can be felt. In phase 5 these estimates are what robots report to the map.

Also estimate the robot's own tyre factor from its history, and how many trips that takes.

## Step 3: driver D

Try on validation worlds, one seed each, at the same number of samples:
- **D-window:** the last 2 s of sensor readings as extra inputs to the network of C;
- **D-recurrent:** a GRU that carries memory across trips;
- **D-sensor:** C plus the outputs of the grip sensor (grip, certainty, own tyre factor).
The critic may keep its privileged inputs. The best on validation is trained with seeds 1, 2, 3 and
scored on test exactly like C. If two are within noise, take the simpler one.

## Done-check

1. Table: A, C, D, H, R, HR, F at 1% incidents, test worlds, 20 000 trips, with intervals.
2. Accuracy of the grip sensor by driving situation, with calibration.
3. What D does differently from C: speed before, on and after slick stretches; does it adapt to its
   tyres; does it test the floor with short brakes?
4. Same seed, same result for any number of threads; exported policies run in `policy.rs`.

## Expectation, written before any result

Feeling the floor comes too late for short wet stretches, so (1) should bring little; knowing its
own tyres (2) may bring more. D is expected between C (0.887 m/s) and HR, well below F (1.146).
