# Tweets (thread of 3)

1/
Update on my one-policy humanoid standing experiment (MuJoCo, CPU-only on an M1 MacBook Air):
1 network, no robot ID. It only feels its own joints + tilt.
Trained on Asimov 1, Unitree G1, H1 + randomly varied copies. ~304M sim steps, ~28 h. 🧵

2/
Then I tested it on 3 Unitree robots it never saw in training (sim, 50 runs, shoves up to 0.6 m/s):
Asimov 46/50 up · G1 43/50 · H1 48/50
R1 (unseen): 17/50
H1-2 (unseen): falls 9/10 even standing still
H2 (unseen): falls in ~2 s

3/
Policy off → every robot collapses in 1–2 s, so it's really balancing.
Still not perfect: sim only, no sensor noise/delay, 2 sim-only inputs, and 2 of 3 unseen robots don't stand yet.
Next: find what H1-2/H2 lack, add realism, then walking.

# LinkedIn

Update: can one standing policy work on humanoids it has never seen?

I'm training a single standing + push-recovery policy in MuJoCo, CPU-only on my M1 MacBook Air. It's one network with no robot ID: it only feels its own joints, motor effort and body tilt.

It was trained on Asimov 1, Unitree G1 and H1, plus randomly varied copies of them (size, mass, motor strength). Two teacher policies that see hidden body facts taught one student that doesn't. ~304M simulation steps, ~28 hours.

Then I tested it, unchanged, on three Unitree robots it never saw in training. Honest results (sim, 50 runs, shoves up to 0.6 m/s):
• Asimov 46/50 stay up, G1 43/50, H1 48/50
• R1 (unseen): stands still well, 17/50 under shoves
• H1-2 (unseen): falls 9 of 10 runs even with no shoves
• H2 (unseen): falls within ~2 s

With the policy switched off, every robot collapses in 1–2 s, so the balancing is really learned.

Still not perfect, and simulation only: no sensor noise or delay, two inputs come straight from the simulator, and two of three unseen robots don't stand yet. Next: find what H1-2 and H2 lack, add realism, then walking.

#robotics #reinforcementlearning #humanoid #mujoco
