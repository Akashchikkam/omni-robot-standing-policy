"""Ranges for the body-variant formula, in body units (L = leg length hip-to-sole, M = total mass, g = 9.81).

STAGE 1 = the measured range of all 12 real robots (6 training + 6 unseen), logs/measure_segments_all.log.
WIDE    = our own wider limits, so future robots we have never seen also fall inside.
Training starts at stage 1 and widens step by step towards WIDE (range(k) for k in 0..1).
"""
G = 9.81

# name: (stage-1 min, stage-1 max, wide min, wide max)
RANGES = {
    "mass_kg":        (3.1, 80.9, 2.0, 120.0),
    "leg_len_m":      (0.25, 1.01, 0.15, 1.10),
    "torso_pct":      (32.6, 59.4, 25.0, 65.0),
    "head_pct":       (0.0, 4.7, 0.0, 10.0),
    "arms_pct":       (0.0, 23.8, 0.0, 30.0),
    "thigh_pct":      (9.7, 27.3, 6.0, 32.0),     # each leg
    "shin_pct":       (1.3, 8.2, 1.0, 10.0),
    "foot_pct":       (0.9, 7.9, 0.5, 10.0),
    "thigh_len_L":    (0.42, 0.51, 0.36, 0.56),
    "shin_len_L":     (0.38, 0.50, 0.32, 0.56),
    "ankle_h_L":      (0.06, 0.13, 0.04, 0.18),
    "thigh_gyr":      (0.25, 0.51, 0.20, 0.55),   # radius of gyration / segment length
    "shin_gyr":       (0.21, 0.50, 0.18, 0.55),
    "foot_len_L":     (0.21, 0.49, 0.15, 0.55),
    "foot_w_L":       (0.04, 0.29, 0.03, 0.32),
    "hip_w_L":        (0.16, 0.47, 0.12, 0.55),
    "com_h_L":        (0.98, 1.14, 0.90, 1.25),
    "upper_com_L":    (1.23, 1.43, 1.15, 1.55),
    "hip_tau":        (0.22, 0.64, 0.15, 0.80),   # torque limit / (M g L)
    "knee_tau":       (0.22, 0.74, 0.15, 0.90),
    "ankle_tau":      (0.08, 0.64, 0.06, 0.75),
    "ankle_roll_tau": (0.02, 0.64, 0.02, 0.75),
    "hip_kp":         (0.2, 1.2, 0.15, 1.5),      # kp per radian / (M g L)
    "knee_kp":        (0.3, 1.7, 0.2, 2.0),
    "ankle_kp":       (0.1, 0.5, 0.07, 0.7),
}


def range_at(name, k):
    """k = 0: measured range of the 12 robots; k = 1: the wide range; in between: linear widening."""
    a, b, wa, wb = RANGES[name]
    return a + k * (wa - a), b + k * (wb - b)


if __name__ == "__main__":
    import math
    for k in (0.0, 0.5, 1.0):
        lo, hi = range_at("leg_len_m", k)
        print(f"k={k}: time unit sqrt(L/g) {math.sqrt(lo / G):.3f}-{math.sqrt(hi / G):.3f} s")
    for n in RANGES:
        print(f"{n:15s} " + "   ".join(f"k={k}: {range_at(n, k)[0]:6.2f}-{range_at(n, k)[1]:6.2f}" for k in (0.0, 0.5, 1.0)))
