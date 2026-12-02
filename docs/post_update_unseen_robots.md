Update: can ONE standing policy work on humanoids it has never seen?

Last time I shared how I'm training a single standing + push-recovery policy for several humanoid robots in MuJoCo, CPU-only on my M1 MacBook Air. This update is about the harder question: what happens on robots the policy was never trained on?

What I trained
• Training robots: Asimov 1, Unitree G1, Unitree H1.
• Plus procedurally varied copies of them every episode: 0.85–1.2× size, lighter/heavier bodies, heavier upper bodies, stronger/weaker motors, even single motors much weaker than the rest.
• Two "teacher" policies (one for recovering from shoves, one for quiet standing) were trained with PPO and allowed to see hidden facts about the body (mass, motor strength, friction).
• Then ONE "student" network learned from both teachers. It sees only what the robot feels: its last ~0.5 s of joint angles, speeds, motor effort and body tilt. No robot ID, no body description, no switching between policies.
• Total so far: ~304M simulation steps over 53 training runs, ~28 hours, all on a laptop CPU.

How I tested it on unseen robots
I loaded three Unitree humanoids that were never used in training — R1, H1-2 and H2 — mapped their leg/waist joints to the same 13 commands, and ran the same policy unchanged.

Honest results (simulation, 50 episodes per test, random shoves up to 0.6 m/s)
• Asimov: 46/50 stay up
• G1: 43/50
• H1: 48/50
• R1 (unseen): stands still well, but only 17/50 stay up under shoves
• H1-2 (unseen): falls in 9 of 10 runs even with no shoves
• H2 (unseen): falls within ~2 s every time

A sanity check I ran because I wanted to be sure nothing was "faked": with the policy switched off (robot just holding its default pose), every robot collapses in 1–2 s. With the policy on, it moves each joint 12–17° on average to keep balance, 50 times a second.

What I learned
• Training on varied bodies clearly helps: R1 went from spinning and drifting almost a metre to standing nearly still.
• But "varied" isn't the same as "covers everything". H2 has a very small ankle-roll motor for a 71 kg robot and a heavy torso on extra waist joints. Making individual motors weaker in training did not fix it.
• After a hard shove, the policy steps wide to catch itself and doesn't always step back. Quiet-standing tests hid this; watching it did not.

Still not perfect, and still simulation only
• No sensor noise, no delays, flat ground only.
• Two inputs (pelvis speed and height) come straight from the simulator; a real robot can't read them directly.
• Two of three unseen robots don't stand yet.

Next: find exactly what H1-2 and H2 lack, widen training to cover it (still without training on them), then add realism (noise, latency, slopes) before moving on to walking.

#robotics #reinforcementlearning #humanoid #mujoco #simulation
