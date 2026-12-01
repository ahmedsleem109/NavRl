"""Safety filter for the velocity gate: a control barrier function (CBF) on the robot bodies.

Every command that reaches a navRl robot's wheels (Nav2's when the policy says PROCEED, the
trained controller's for BACK_OFF / MAKE_WAY) passes through `SafetyFilter.filter`, which
changes it as little as possible so that, for every neighbour j,

    h_ij = |c_i - c_j| - (r_i + r_j + margin)     (c = body-circle centre, r = body radius)
    dh_ij/dt >= -alpha * h_ij

i.e. the gap may only shrink exponentially slowly, so it never goes below `margin`
(Ames et al., "Control Barrier Functions: Theory and Applications", 2019; the multi-agent,
decentralised form as in Wang, Ames & Egerstedt 2017 / Cheng et al. 2020). Each robot only
constrains its own command and assumes the worst about the neighbour: a neighbour's motion
towards it counts, motion away does not. Non-cooperative robots are just neighbours.

For a unicycle the body centre c = p + off * (cos th, sin th) moves with
    dc/dt = v * (cos th, sin th) + w * off * (-sin th, cos th),
so each constraint is linear in (v, w):  a_v * v + a_w * w <= b. With the robot's turn rate
kept, it is a bound on v; the filter keeps the nearest v inside all bounds, and stops
(v = w = 0) when the bounds contradict each other.

Why: in the Open-RMF comparison 9 of 50 navRl corridor episodes had light contacts (<= 2.3 cm
body overlap), most while Nav2 drove both robots at full speed into a corridor mouth; Nav2's
costmap treats other robots as obstacles only once they are in its (delayed) local costmap.
"""
import numpy as np

# Gazebo waffle_gt: body circle around box (0.265 m) + skirt (r 0.16), centred 0.064 m behind
BODY_OFF, BODY_R = -0.064, 0.19


class SafetyFilter:
    def __init__(self, n, filtered, margin=0.06, alpha=1.2, sense=2.0, off=BODY_OFF, rad=BODY_R):
        self.n = n
        self.filtered = np.asarray(filtered, bool)   # robots whose commands we may change
        self.margin, self.alpha, self.sense = margin, alpha, sense
        self.off, self.rad = off, rad
        self.active = np.zeros(n, bool)              # filter changed the last command (logging)

    def _centre(self, pose):
        return pose[:, :2] + self.off * np.stack([np.cos(pose[:, 2]), np.sin(pose[:, 2])], -1)

    def filter(self, i, v, w, pose, vel):
        """Safe (v, w) for robot i. pose (N, 3) world x, y, yaw; vel (N, 2) body v, w."""
        if not self.filtered[i]:
            return v, w
        c = self._centre(pose)
        th = pose[i, 2]
        head = np.array([np.cos(th), np.sin(th)])
        side = np.array([-np.sin(th), np.cos(th)])
        lo, hi = -np.inf, np.inf
        for j in range(self.n):
            if j == i:
                continue
            d = c[j] - c[i]
            dist = float(np.hypot(*d))
            if dist > self.sense or dist < 1e-6:
                continue
            u = d / dist                                   # from i towards j
            h = dist - 2 * self.rad - self.margin
            thj = pose[j, 2]
            vj = vel[j, 0] * np.array([np.cos(thj), np.sin(thj)]) \
                + vel[j, 1] * self.off * np.array([-np.sin(thj), np.cos(thj)])
            closing_j = min(float(vj @ u), 0.0)            # j moving towards i (worst case)
            # dh/dt = (vj - vi) . u >= -alpha h   <=>   (vi . u) <= alpha h + vj . u
            a_v, a_w = float(head @ u), float(side @ u) * self.off
            b = self.alpha * h + closing_j - a_w * w
            if a_v > 1e-3:
                hi = min(hi, b / a_v)
            elif a_v < -1e-3:
                lo = max(lo, b / a_v)
            elif b < 0:                                     # sideways and already too close:
                lo, hi = 0.0, 0.0                           # don't push, turning is the fix
        if lo > hi:
            self.active[i] = True
            return 0.0, 0.0
        v2 = float(np.clip(v, lo, hi))
        self.active[i] = abs(v2 - v) > 1e-3
        return v2, w
