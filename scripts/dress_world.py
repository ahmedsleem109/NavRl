"""Dressed copy of a generated Gazebo world for demo videos: a warehouse look, same physics.

python scripts/dress_world.py <world> <task> <out_dir> [--foreign 1 5]

Writes <out_dir>/world.world and <out_dir>/robot{i}.model. Every collision shape of the world
and of the robots is unchanged (the lidar is a CPU ray sensor, which only sees collisions), so
robots behave exactly as in the plain world. Only visuals are added:
  - blocks (min side >= 0.6 m) -> pallet racks (blue uprights, orange beams, pallets, boxes)
  - thin walls -> building walls; concrete floor, yellow safety lines around racks
  - each robot's goal -> a drop-off pad in the robot's colour
  - robots: stock TurtleBot3 Waffle look, a colour stripe and front light bar for identification
  - other vendor's robots (--foreign): orange stripe and an amber beacon
"""
import argparse
import os
import random
import re

import yaml

COLORS = [(0.20, 0.55, 0.95), (0.95, 0.35, 0.45), (0.30, 0.80, 0.50), (0.95, 0.75, 0.20),
          (0.65, 0.45, 0.95), (0.20, 0.80, 0.85), (0.95, 0.55, 0.80), (0.60, 0.80, 0.25)]
FOREIGN = (1.0, 0.45, 0.05)


def mat(c, a=1.0, emissive=None):
    r, g, b = c
    e = f"<emissive>{emissive[0]} {emissive[1]} {emissive[2]} 1</emissive>" if emissive else ""
    tr = f"<transparency>{1 - a:.2f}</transparency>" if a < 1 else ""
    return (f"<material><ambient>{r:.3f} {g:.3f} {b:.3f} 1</ambient><diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>"
            f"<specular>0.1 0.1 0.1 1</specular>{e}</material>{tr}")


class V:
    def __init__(self):
        self.out, self.k = [], 0

    def box(self, x, y, z, sx, sy, sz, c, yaw=0.0, a=1.0, emissive=None):
        self.k += 1
        self.out.append(f"<visual name='d{self.k}'><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose>"
                        f"<geometry><box><size>{sx:.3f} {sy:.3f} {sz:.3f}</size></box></geometry>"
                        f"<cast_shadows>{'true' if sz > 0.02 else 'false'}</cast_shadows>{mat(c, a, emissive)}</visual>")

    def cyl(self, x, y, z, r, h, c, emissive=None):
        self.k += 1
        self.out.append(f"<visual name='d{self.k}'><pose>{x:.3f} {y:.3f} {z:.3f} 0 0 0</pose>"
                        f"<geometry><cylinder><radius>{r}</radius><length>{h}</length></cylinder></geometry>"
                        f"{mat(c, 1.0, emissive)}</visual>")


def rack(v, cx, cy, sx, sy, rng, height=0.95):
    """Pallet rack filling the block footprint."""
    along_x = sx >= sy
    L, S = (sx, sy) if along_x else (sy, sx)

    def P(u, w):                    # rack frame (u along, w across) -> world
        return (cx + u, cy + w) if along_x else (cx + w, cy + u)

    def B(u, w, z, su, sw, sz, c):
        x, y = P(u, w)
        v.box(x, y, z, *((su, sw) if along_x else (sw, su)), sz, c)

    rows = 2 if S > 1.3 else 1
    depth = S / rows
    nb = max(1, round(L / 1.3))
    bay = L / nb
    levels = [0.0, 0.48]
    blue, orange, wood = (0.12, 0.24, 0.55), (0.95, 0.42, 0.08), (0.62, 0.47, 0.30)
    for r in range(rows):
        w0 = -S / 2 + depth * (r + 0.5)
        for k in range(nb + 1):     # uprights
            u = -L / 2 + k * bay
            u = min(max(u, -L / 2 + 0.035), L / 2 - 0.035)
            for side in (-1, 1):
                B(u, w0 + side * (depth / 2 - 0.035), height / 2, 0.07, 0.07, height, blue)
        for z in levels[1:] + [height - 0.03]:   # beams
            for side in (-1, 1):
                B(0, w0 + side * (depth / 2 - 0.035), z, L, 0.05, 0.08, orange)
        for k in range(nb):
            u0 = -L / 2 + (k + 0.5) * bay
            for z in levels:
                zp = z + (0.05 if z == 0 else 0.09)
                B(u0, w0, zp, bay - 0.16, depth - 0.18, 0.10, wood)          # pallet
                if rng.random() < 0.12:
                    continue
                # load: one wrapped stack or 2-3 cartons
                if rng.random() < 0.35:
                    h = rng.uniform(0.25, 0.36)
                    B(u0, w0, zp + 0.05 + h / 2, bay - 0.24, depth - 0.24, h, (0.86, 0.86, 0.84))
                else:
                    n = rng.choice([2, 3])
                    wdt = (bay - 0.24) / n
                    for q in range(n):
                        h = rng.uniform(0.18, 0.36)
                        tone = rng.uniform(0.85, 1.1)
                        B(-bay / 2 + 0.12 + wdt * (q + 0.5) + u0, w0, zp + 0.05 + h / 2,
                          wdt - 0.03, depth - 0.26, h,
                          (min(1, 0.66 * tone), min(1, 0.48 * tone), min(1, 0.30 * tone)))


def stock_look(m):
    """The stock TurtleBot3 Waffle appearance (turtlebot3_gazebo's model.sdf): STL meshes with
    dark grey materials. Our model uses the .dae meshes, which have no colour and render white."""
    swaps = [("meshes/waffle_base.dae", "meshes/bases/waffle_base.stl", 0.3),
             ("meshes/lds.dae", "meshes/sensors/lds.stl", 0.2),
             ("meshes/tire.dae", "meshes/wheels/right_tire.stl", 0.2),   # left wheel (y +0.144), as stock
             ("meshes/tire.dae", "meshes/wheels/left_tire.stl", 0.2)]
    for old, new, g in swaps:
        k = m.index(old)
        m = m[:k] + new + m[k + len(old):]
        e = m.index("</geometry>", k) + len("</geometry>")
        m = m[:e] + f"<material><ambient>{g} {g} {g} 1</ambient><diffuse>{g} {g} {g} 1</diffuse></material>" + m[e:]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("world")
    ap.add_argument("task")
    ap.add_argument("out")
    ap.add_argument("--foreign", type=int, nargs="*", default=[])
    ap.add_argument("--model", default="waffle_gt_gated.model")
    ap.add_argument("--share", default=os.path.join(os.path.dirname(__file__), "..", "ros2_ws", "src",
                                                     "fleet_scenarios"))
    a = ap.parse_args()
    src = open(os.path.join(a.share, "worlds", a.world + ".world")).read()
    task = yaml.safe_load(open(os.path.join(a.share, "tasks", a.world + ".yaml")))["tasks"][a.task]
    links = re.findall(r"<link name=\"(w\d+)\"><pose>([^<]*)</pose><collision name='c'><geometry><box><size>([^<]*)</size>", src)
    boxes = []
    for name, pose, size in links:
        x, y, *_ = map(float, pose.split())
        sx, sy, _ = map(float, size.split())
        boxes.append((name, x, y, sx, sy))
    xs = [b[1] - b[3] / 2 for b in boxes] + [b[1] + b[3] / 2 for b in boxes]
    ys = [b[2] - b[4] / 2 for b in boxes] + [b[2] + b[4] / 2 for b in boxes]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    rng = random.Random(7)
    v = V()
    # floor: concrete inside, darker apron outside
    v.box((x0 + x1) / 2, (y0 + y1) / 2, 0.001, x1 - x0 + 12, y1 - y0 + 12, 0.002, (0.20, 0.21, 0.23))
    v.box((x0 + x1) / 2, (y0 + y1) / 2, 0.003, x1 - x0, y1 - y0, 0.002, (0.58, 0.58, 0.56))
    yellow = (0.98, 0.78, 0.05)
    for name, x, y, sx, sy in boxes:
        if min(sx, sy) >= 0.6:
            rack(v, x, y, sx, sy, rng)
            o, lw = 0.10, 0.05      # safety line around the rack
            v.box(x, y - sy / 2 - o, 0.005, sx + 2 * o, lw, 0.002, yellow)
            v.box(x, y + sy / 2 + o, 0.005, sx + 2 * o, lw, 0.002, yellow)
            v.box(x - sx / 2 - o, y, 0.005, lw, sy + 2 * o, 0.002, yellow)
            v.box(x + sx / 2 + o, y, 0.005, lw, sy + 2 * o, 0.002, yellow)
        else:                       # building wall + kick plate
            v.box(x, y, 0.45, sx, sy, 0.9, (0.78, 0.80, 0.83))
            v.box(x, y, 0.06, sx + 0.01, sy + 0.01, 0.12, (0.25, 0.27, 0.30))
    for i, g in enumerate(task["goals"]):
        c = FOREIGN if i in a.foreign else COLORS[i % len(COLORS)]
        v.box(g[0], g[1], 0.006, 0.56, 0.56, 0.002, c)
        v.box(g[0], g[1], 0.0065, 0.44, 0.44, 0.002, (0.58, 0.58, 0.56))
        v.box(g[0], g[1], 0.007, 0.30, 0.30, 0.002, c, a=0.8)
    dressing = ("<model name='dressing'><static>true</static><link name='l'>" + "".join(v.out) +
                "</link></model>")
    # plain wall visuals off (the dressing draws them); collisions untouched
    world = re.sub(r"<visual name='v'>.*?</visual>", "", src, flags=re.S)
    scene = ("<scene><ambient>0.55 0.55 0.57 1</ambient><background>0.16 0.17 0.19 1</background>"
             "<shadows>true</shadows><grid>false</grid></scene>"
             "<light name='fill' type='directional'><cast_shadows>false</cast_shadows>"
             "<diffuse>0.35 0.35 0.38 1</diffuse><specular>0.05 0.05 0.05 1</specular>"
             "<direction>0.4 0.6 -1</direction></light>")
    world = world.replace("<include><uri>model://ground_plane</uri></include>",
                          "<include><uri>model://ground_plane</uri></include>" + scene, 1)
    world = world.replace("</world>", dressing + "</world>", 1)
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, "world.world"), "w").write(world)
    base = open(os.path.join(a.share, "models", a.model)).read()
    base = stock_look(base)
    for i in range(len(task["starts"])):
        c = FOREIGN if i in a.foreign else COLORS[i % len(COLORS)]
        # identification only: a colour stripe across the rear deck and a light bar at the front
        extra = ("<visual name='id_stripe'><pose>-0.17 0 0.094 0 0 0</pose><geometry><box><size>0.05 0.25 0.004</size></box></geometry>"
                 f"{mat(c)}</visual>"
                 "<visual name='id_light'><pose>0.072 0 0.06 0 0 0</pose><geometry><box><size>0.008 0.18 0.016</size></box></geometry>"
                 f"{mat(c, emissive=c)}</visual>")
        m = base
        if i in a.foreign:
            # another vendor's robot: amber beacon on a short mast
            extra += ("<visual name='mast'><pose>-0.17 0.09 0.13 0 0 0</pose><geometry><cylinder><radius>0.006</radius><length>0.08</length></cylinder></geometry>"
                      f"{mat((0.15, 0.15, 0.15))}</visual>"
                      "<visual name='beacon'><pose>-0.17 0.09 0.185 0 0 0</pose><geometry><cylinder><radius>0.022</radius><length>0.035</length></cylinder></geometry>"
                      f"{mat((1.0, 0.6, 0.0), emissive=(1.0, 0.5, 0.0))}</visual>")
            m = m.replace("<model name=\"turtlebot3_waffle\">", "<model name=\"vendor_b_amr\">", 1)
        k = m.index('<link name="base_link">')
        e = m.index("</link>", k)
        m = m[:e] + extra + m[e:]
        m = re.sub(r"<visual name=\"sensor_skirt_visual\">.*?</visual>", "", m, count=1, flags=re.S)
        open(os.path.join(a.out, f"robot{i}.model"), "w").write(m)
    print(a.out, len(v.out), "visuals")


if __name__ == "__main__":
    main()
