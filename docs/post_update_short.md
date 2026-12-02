# Tweets (thread of 3, reply to / quote the previous post)

1/
Update 🧪 on the CPU-only omni humanoid policy (M1 MacBook, no GPU):
It's now ONE network, no switch, no robot ID. It only feels its own joints + tilt.
Trained on Asimov 1, G1, H1 + randomly varied copies. Big question: does it work on robots it never saw? 🧵

2/
Tested on 3 Unitree robots never used in training (sim, 50 runs, shoves up to 0.6 m/s):
Asimov 46/50 stay up · G1 43/50 · H1 48/50
R1 (unseen): 17/50
H1-2 (unseen): falls 9/10 even standing still
H2 (unseen): falls in ~2 s

3/
Policy off → every robot collapses in 1–2 s, so the balance is learned, not hard-coded.
Still WIP: sim only, no sensor noise/delay, and 2 of 3 unseen robots don't stand yet.
Next: fix H1-2/H2, add realism, then walking.
github.com/Akashchikkam/omni-robot-standing-policy

# LinkedIn

Update on my CPU-only omni / universal humanoid policy experiment (M1 MacBook, no GPU) 🧪

Last time: one policy kept Asimov 1, Unitree G1 and Unitree H1 standing and recovering from shoves. Since then:
• It's now ONE network: no switching between policies, no robot ID. It only feels its own joints, motor effort and body tilt.
• Training now also uses randomly varied copies of the robots (size, mass, motor strength), so it can't just memorise three bodies.
• ~304M simulation steps, ~28 hours, still all on the laptop CPU.

The big test: three Unitree robots it never saw in training (R1, H1-2, H2), same policy, unchanged.
Honest results (sim, 50 runs, shoves up to 0.6 m/s):
• Asimov 46/50 stay up, G1 43/50, H1 48/50
• R1 (unseen): stands still well, 17/50 under shoves
• H1-2 (unseen): falls 9 of 10 runs even with no shoves
• H2 (unseen): falls within ~2 s

With the policy switched off, every robot collapses in 1–2 s, so the balancing is really learned.

Still not perfect, and simulation only: no sensor noise or delay, two inputs come straight from the simulator, and two of three unseen robots don't stand yet. Next: find what H1-2 and H2 lack, add realism, then walking.

github.com/Akashchikkam/omni-robot-standing-policy

#robotics #reinforcementlearning #humanoid #mujoco
