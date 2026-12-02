"""Render a scene JSON (export_scene.py) as a 3D replay with Blender (EEVEE), PNG frames.

blender -b -P scripts/demo3d/render_blender.py -- scene.json out_dir [--res 1080] [--orbit 0]
    [--tilt 52] [--samples 16] [--frames a:b]
Also writes out_dir/anchors.json: per frame, the screen position of each episode's label anchor
(for the 2D text overlay of compose_video.py).
"""
import json
import math
import os
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
scene_file, out_dir = argv[0], argv[1]
opt = dict(res=1080, orbit=0.0, tilt=52.0, samples=16, frames="", lens=40.0, zoom=1.0, aspect="1:1")
k = 2
while k < len(argv):
    opt[argv[k].lstrip("-")] = argv[k + 1]
    k += 2
RES = int(opt["res"])
ORBIT, TILT, LENS, ZOOM = float(opt["orbit"]), float(opt["tilt"]), float(opt["lens"]), float(opt["zoom"])
AW, AH = map(int, opt["aspect"].split(":"))
S = json.load(open(scene_file))
NF = S["n_frames"]
os.makedirs(out_dir, exist_ok=True)

COLORS = ["#4C9BE8", "#F2C14E", "#57C785", "#E5566B", "#A77BE0", "#4FD1C5", "#F78FB3", "#9BE15D"]
FOREIGN_BODY, FOREIGN_TRIM = "#FF8A1F", "#202020"
WALL, FLOOR, PAD, BG = "#2A3039", "#0E1014", "#1E232B", "#08090C"
WALL_H = 0.30


def rgb(h, a=1.0):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]   # sRGB -> linear
    return (*c, a)


# ------------------------------------------------------------------ scene reset
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
    try:
        sc.render.engine = eng
        break
    except TypeError:
        pass
try:
    sc.eevee.taa_render_samples = int(opt["samples"])
except Exception:
    pass
for attr, val in (("use_shadows", True), ("use_raytracing", False)):
    try:
        setattr(sc.eevee, attr, val)
    except Exception:
        pass
sc.render.resolution_x = RES * AW // max(AW, AH)
sc.render.resolution_y = RES * AH // max(AW, AH)
sc.render.fps = S["fps"]
sc.frame_start, sc.frame_end = 1, NF
if opt["frames"]:
    a_, b_ = opt["frames"].split(":")
    sc.frame_start, sc.frame_end = int(a_), int(b_)
sc.render.image_settings.file_format = "PNG"
sc.render.filepath = os.path.join(out_dir, "f_")
try:
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
except Exception:
    try:
        sc.view_settings.view_transform = "Filmic"
    except Exception:
        pass

world = bpy.data.worlds.new("w")
sc.world = world
world.use_nodes = True
bgn = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
bgn.inputs[0].default_value = rgb(BG)
bgn.inputs[1].default_value = 0.6


def mat(name, color, rough=0.5, emit=0.0, metal=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = rgb(color)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    for nm in ("Emission Color", "Emission"):
        if nm in b.inputs:
            b.inputs[nm].default_value = rgb(color)
            break
    b.inputs["Emission Strength"].default_value = emit
    return m, b


def box(name, x0, y0, x1, y1, z0, z1, m):
    bpy.ops.mesh.primitive_cube_add(size=1, location=((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    o = bpy.context.object
    o.name = name
    o.scale = (x1 - x0, y1 - y0, z1 - z0)
    o.data.materials.append(m)
    return o


def cyl(name, r, h, loc, m, parent=None, verts=32):
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=h, location=loc, vertices=verts)
    o = bpy.context.object
    o.name = name
    o.data.materials.append(m)
    if parent:
        o.parent = parent
    bpy.ops.object.shade_smooth()
    return o


m_wall, _ = mat("wall", WALL, rough=0.6)
m_walltop, _ = mat("walltop", "#3B434F", rough=0.5, emit=0.05)
m_floor, _ = mat("floor", FLOOR, rough=0.9)
m_pad, _ = mat("pad", PAD, rough=0.8)
m_dark, _ = mat("dark", "#2B2F36", rough=0.4, metal=0.3)
m_lidar, _ = mat("lidar", "#111317", rough=0.25, metal=0.6)

# ------------------------------------------------------------------ maps
xs, ys = [], []
for e in S["episodes"]:
    W, H = e["size"]
    dx, dy = e["dx"], e["dy"]
    xs += [dx, dx + W]
    ys += [dy, dy + H]
    box("pad", dx, dy, dx + W, dy + H, -0.02, 0.0, m_pad)
    for (x0, y0, x1, y1) in e["walls"]:
        box("wall", dx + x0, dy + y0, dx + x1, dy + y1, 0.0, WALL_H, m_wall)
        box("walltop", dx + x0, dy + y0, dx + x1, dy + y1, WALL_H, WALL_H + 0.012, m_walltop)
cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
span = max(max(xs) - min(xs), (max(ys) - min(ys)) * AW / AH)
bpy.ops.mesh.primitive_plane_add(size=200, location=(cx, cy, -0.03))
bpy.context.object.data.materials.append(m_floor)

# ------------------------------------------------------------------ robots, goals, trails
BODY_OFF = -0.064


def robot(name, color, foreign):
    root = bpy.data.objects.new(name, None)
    sc.collection.objects.link(root)
    if foreign:
        m_body, _ = mat(name + "_b", FOREIGN_BODY, rough=0.35, emit=0.15)
        m_trim, _ = mat(name + "_t", FOREIGN_TRIM, rough=0.4)
        m_beacon, bb = mat(name + "_beacon", "#FF2A2A", emit=12.0)
        base = cyl(name + "_base", 0.17, 0.06, (BODY_OFF, 0, 0.05), m_trim, root)
        bpy.ops.mesh.primitive_cube_add(size=1, location=(BODY_OFF, 0, 0.14))
        b = bpy.context.object
        b.scale = (0.30, 0.28, 0.14)
        b.data.materials.append(m_body)
        b.parent = root
        cyl(name + "_mast", 0.018, 0.30, (BODY_OFF - 0.06, 0, 0.36), m_trim, root, 12)
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.045, location=(BODY_OFF - 0.06, 0, 0.53))
        s = bpy.context.object
        s.data.materials.append(m_beacon)
        s.parent = root
        bpy.ops.object.shade_smooth()
    else:
        m_body, _ = mat(name + "_b", color, rough=0.3, emit=0.6)
        cyl(name + "_skirt", 0.16, 0.05, (BODY_OFF, 0, 0.045), m_dark, root)
        bpy.ops.mesh.primitive_cube_add(size=1, location=(BODY_OFF, 0, 0.11))
        b = bpy.context.object
        b.scale = (0.265, 0.265, 0.09)
        b.data.materials.append(m_body)
        b.parent = root
        bpy.ops.object.modifier_add(type="BEVEL")
        b.modifiers[-1].width = 0.02
        b.modifiers[-1].segments = 3
        cyl(name + "_lidar", 0.05, 0.05, (BODY_OFF + 0.02, 0, 0.18), m_lidar, root)
        # heading nub so the direction of travel is readable when sped up
        bpy.ops.mesh.primitive_cube_add(size=1, location=(0.07, 0, 0.162))
        n = bpy.context.object
        n.scale = (0.06, 0.12, 0.012)
        n.data.materials.append(mat(name + "_nub", "#FFFFFF", emit=1.5)[0])
        n.parent = root
    return root


def goal_ring(name, color, loc):
    bpy.ops.mesh.primitive_torus_add(major_radius=0.22, minor_radius=0.018, location=(*loc, 0.01))
    o = bpy.context.object
    o.name = name
    m, b = mat(name + "_m", color, emit=0.6)
    o.data.materials.append(m)
    return o, b


def trail(name, color, pts):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = 0.022
    cu.bevel_resolution = 2
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for p, (x, y) in zip(sp.points, pts):
        p.co = (x, y, 0.012, 1)
    cu.bevel_factor_mapping_end = "SPLINE"
    o = bpy.data.objects.new(name, cu)
    sc.collection.objects.link(o)
    m, b = mat(name + "_m", color, emit=1.2)
    o.data.materials.append(m)
    return o, cu


fps = S["fps"]
for ei, e in enumerate(S["episodes"]):
    dx, dy = e["dx"], e["dy"]
    N = len(e["goals"])
    tf = S["t"]
    for i in range(N):
        foreign = i in e["foreign"]
        col = FOREIGN_BODY if foreign else COLORS[i % len(COLORS)]
        r = robot(f"r{ei}_{i}", col, foreign)
        g, gb = goal_ring(f"g{ei}_{i}", col, (dx + e["goals"][i][0], dy + e["goals"][i][1]))
        ta = e["t_arrive"][i]
        P = e["pos"]
        Y = e["yaw"]
        for f in range(NF):
            fr = f + 1
            r.location = (dx + P[f][i][0], dy + P[f][i][1], 0.0)
            r.rotation_euler = (0, 0, Y[f][i])
            r.keyframe_insert("location", frame=fr)
            r.keyframe_insert("rotation_euler", frame=fr)
        # goal ring: pulses up when its robot arrives
        if ta is not None:
            fa = int(ta / S["speed"] * fps) + 1
            for fr, s, em in ((1, 1.0, 0.6), (fa - 1, 1.0, 0.6), (fa + 4, 1.6, 9.0), (fa + 12, 1.15, 4.0)):
                if fr < 1:
                    continue
                g.scale = (s, s, s)
                g.keyframe_insert("scale", frame=fr)
                gb.inputs["Emission Strength"].default_value = em
                gb.inputs["Emission Strength"].keyframe_insert("default_value", frame=fr)
        # trail: the path driven so far
        pts = [(dx + P[f][i][0], dy + P[f][i][1]) for f in range(NF)]
        if len(pts) > 1:
            o, cu = trail(f"tr{ei}_{i}", col, pts)
            cu.bevel_factor_end = 0.0
            cu.keyframe_insert("bevel_factor_end", frame=1)
            cu.bevel_factor_end = 1.0
            cu.keyframe_insert("bevel_factor_end", frame=NF)
            TW = int(opt.get("trail", 60))          # trail = the last TW frames of the path
            if TW and NF > TW:
                cu.bevel_factor_start = 0.0
                cu.keyframe_insert("bevel_factor_start", frame=1)
                cu.keyframe_insert("bevel_factor_start", frame=TW)
                cu.bevel_factor_start = (NF - TW) / (NF - 1)
                cu.keyframe_insert("bevel_factor_start", frame=NF)
            cu.bevel_factor_mapping_start = "SPLINE"
    for ob in bpy.data.objects:
        ad = ob.animation_data
        if ad and ad.action:
            try:
                for fc in ad.action.fcurves:
                    for kp in fc.keyframe_points:
                        kp.interpolation = "LINEAR"
            except Exception:
                pass
for cu in bpy.data.curves:
    ad = cu.animation_data
    if ad and ad.action:
        try:
            for fc in ad.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
        except Exception:
            pass

# ------------------------------------------------------------------ lights, camera
sun = bpy.data.lights.new("sun", "SUN")
sun.energy = 3.2
sun.angle = math.radians(8)
so = bpy.data.objects.new("sun", sun)
so.rotation_euler = (math.radians(40), math.radians(15), math.radians(-35))
sc.collection.objects.link(so)
fill = bpy.data.lights.new("fill", "AREA")
fill.energy = 1500
fill.size = span
fo = bpy.data.objects.new("fill", fill)
fo.location = (cx, cy, 12)
sc.collection.objects.link(fo)

cam = bpy.data.cameras.new("cam")
cam.lens = LENS
co = bpy.data.objects.new("cam", cam)
sc.collection.objects.link(co)
sc.camera = co
tgt = bpy.data.objects.new("tgt", None)
tgt.location = (cx, cy, 0)
sc.collection.objects.link(tgt)
tr = co.constraints.new("TRACK_TO")
tr.target = tgt
tr.track_axis = "TRACK_NEGATIVE_Z"
tr.up_axis = "UP_Y"
fov = 2 * math.atan(18 / LENS)                       # 36 mm sensor width
dist = (span * 0.56 / ZOOM) / math.tan(fov / 2)
tilt = math.radians(TILT)                            # from vertical


def place(yaw_deg, fr):
    yw = math.radians(-90 + yaw_deg)
    co.location = (cx + dist * math.sin(tilt) * math.cos(yw), cy + dist * math.sin(tilt) * math.sin(yw),
                   dist * math.cos(tilt))
    co.keyframe_insert("location", frame=fr)


if ORBIT:
    for fr in range(1, NF + 1, 5):
        place(-ORBIT / 2 + ORBIT * (fr - 1) / max(NF - 1, 1), fr)
else:
    place(0.0, 1)

# ------------------------------------------------------------------ label anchors (screen space)
anchors = []
for f in range(1, NF + 1):
    sc.frame_set(f)
    row = []
    for e in S["episodes"]:
        W, H = e["size"]
        p = world_to_camera_view(sc, co, Vector((e["dx"], e["dy"] + H, WALL_H)))
        row.append([round(p.x, 4), round(1 - p.y, 4)])
    anchors.append(row)
json.dump(dict(anchors=anchors, width=sc.render.resolution_x, height=sc.render.resolution_y),
          open(os.path.join(out_dir, "anchors.json"), "w"))

bpy.ops.render.render(animation=True)
