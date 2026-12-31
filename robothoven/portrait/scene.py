"""Robot half of the portrait. Units: 100 painting pixels. x right, y up, z towards the viewer."""
import bpy, bmesh, numpy as np, math, sys
from mathutils import Vector
from scipy.spatial import cKDTree
fast = '--fast' in sys.argv
P = np.load('lm.npy'); T = np.load('tri.npy')
V = np.c_[P[:, 0] / 100, -P[:, 1] / 100, -P[:, 2] / 100]
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene; rng = np.random.default_rng(3)
def link(name, data): o = bpy.data.objects.new(name, data); sc.collection.objects.link(o); return o
def metal(name, col, rough, scratch=.25, bump=.04, metallic=1):
    m = bpy.data.materials.new(name); m.use_nodes = True; n, l = m.node_tree.nodes, m.node_tree.links; b = n['Principled BSDF']
    b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Metallic'].default_value = metallic
    co = n.new('ShaderNodeTexCoord'); mp = n.new('ShaderNodeMapping'); mp.inputs['Scale'].default_value = (1.2, 14, 6); l.new(co.outputs['Object'], mp.inputs[0])
    t = n.new('ShaderNodeTexNoise'); t.inputs['Scale'].default_value = 3; t.inputs['Detail'].default_value = 8; l.new(mp.outputs[0], t.inputs['Vector'])
    c = n.new('ShaderNodeTexNoise'); c.inputs['Scale'].default_value = 1.6; c.inputs['Detail'].default_value = 6; l.new(co.outputs['Object'], c.inputs['Vector'])
    a = n.new('ShaderNodeMath'); a.operation = 'MULTIPLY_ADD'; a.inputs[1].default_value = scratch; a.inputs[2].default_value = rough - scratch / 2; l.new(c.outputs['Fac'], a.inputs[0]); l.new(a.outputs[0], b.inputs['Roughness'])
    u = n.new('ShaderNodeBump'); u.inputs['Strength'].default_value = bump; u.inputs['Distance'].default_value = .05; l.new(t.outputs['Fac'], u.inputs['Height']); l.new(u.outputs[0], b.inputs['Normal'])
    return m
def glow(name, col, power):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Emission Color'].default_value = (*col, 1); b.inputs['Emission Strength'].default_value = power; b.inputs['Base Color'].default_value = (0, 0, 0, 1); return m
STEEL, DARK = metal('steel', (.60, .585, .56), .33), metal('dark', (.10, .10, .11), .38)
COPPER, BRASS = metal('copper', (.72, .36, .2), .3), metal('brass', (.75, .55, .28), .3)
WIRE = metal('wire', (.56, .60, .585), .36)
LENS = metal('lens', (.004, .004, .006), .04, 0, 0, 0); LENS.node_tree.nodes['Principled BSDF'].inputs['Coat Weight'].default_value = 1
HOT = glow('hot', (1, .22, .07), 5)

# --- face: the landmark mesh, widened by two rings on the outside, then smoothed
oval = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152]
pts, tris = [Vector(v) for v in V], [tuple(t) for t in T]
centre = Vector((10.6, -7.7, 0)); ring = oval
for grow, drop in ((.15, .55), (.16, 1.0), (.14, 1.5)):
    new = []
    for i in ring:
        p = pts[i]; d = (p - centre) * grow; low = max(0, (-p.y - 9.2) / 1.6)      # hardly any growth under the jaw
        pts.append(Vector((p.x + d.x * (1 - .75 * min(low, 1)), p.y + d.y * (1 - .8 * min(low, 1)), p.z - drop))); new.append(len(pts) - 1)
    for k in range(len(ring) - 1): tris += [(ring[k], new[k], ring[k + 1]), (ring[k + 1], new[k], new[k + 1])]
    ring = new
bm = bmesh.new(); vs = [bm.verts.new(p) for p in pts]
for t in tris:
    try: bm.faces.new([vs[i] for i in t])
    except ValueError: pass
bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4); bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
if sum(f.normal.z for f in bm.faces) < 0: bmesh.ops.reverse_faces(bm, faces=bm.faces)
me = bpy.data.meshes.new('face'); bm.to_mesh(me); face = link('face', me)
s = face.modifiers.new('s', 'SUBSURF'); s.levels = s.render_levels = 4
dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(face.evaluated_get(dg)); face.modifiers.clear(); face.data = me
co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3); nr = np.empty_like(co); me.vertices.foreach_get('normal', nr.ravel()); nr = np.array([v.normal[:] for v in me.vertices])
def L(*i): return [tuple(V[k][:2]) if isinstance(k, int) else k for k in i]
seams = [L(9, 336, 296, 334, 293, 300, 383, 372, 345, 454, (13.6, -6.8)),                       # brow
         L(168, 6, 197, 195), L(168, 417, 465, 412, 399, 456, 420, 429, 358, 327, 2),           # side of the nose
         L(327, 426, 436, 432, 422, 424, 418, 421, 200),                                         # mouth plate
         L(345, 352, 411, 425, 426), L(411, 416, 434, 430, 394, 395, 369, 377),                 # cheek, jaw
         L(434, 367, 397, (13.4, -9.3)), L(10, 9), L(332, 333, 334), L((9.35, -4.1), 10)]
line = []
for sm in seams:
    q = np.array(sm, float)
    for _ in range(3): q = np.concatenate([q[:1], np.stack([.75 * q[:-1] + .25 * q[1:], .25 * q[:-1] + .75 * q[1:]], 1).reshape(-1, 2), q[-1:]])
    for a, b in zip(q[:-1], q[1:]): line += [a + (b - a) * t for t in np.linspace(0, 1, max(2, int(np.hypot(*(b - a)) / .01)))]
d, _ = cKDTree(np.array(line)).query(co[:, :2]); w = .042
co -= nr * (.10 * np.clip(1.25 - d / w, 0, 1) ** .6)[:, None]
me.vertices.foreach_set('co', co.ravel()); me.update(); me.polygons.foreach_set('use_smooth', [True] * len(me.polygons)); me.materials.append(STEEL)
# opening in the cheek, where the mechanism shows
hole = np.array([V[k][:2] for k in (352, 411, 416, 434, 367, 401, 323)]); hc = hole.mean(0); hole = hc + (hole - hc) * .74 + np.array([-.20, .04]); hc = hole.mean(0)
def inside(p, poly):
    r = False; j = len(poly) - 1
    for i in range(len(poly)):
        if (poly[i][1] > p[1]) != (poly[j][1] > p[1]) and p[0] < (poly[j][0] - poly[i][0]) * (p[1] - poly[i][1]) / (poly[j][1] - poly[i][1]) + poly[i][0]: r = not r
        j = i
    return r
for _ in range(2): hole = np.stack([.75 * hole + .25 * np.roll(hole, -1, 0), .25 * hole + .75 * np.roll(hole, -1, 0)], 1).reshape(-1, 2)
bm = bmesh.new(); bm.from_mesh(me)
bmesh.ops.delete(bm, geom=[f for f in bm.faces if abs(f.calc_center_median().x - hc[0]) < 2 and inside(f.calc_center_median(), hole)], context='FACES'); bm.to_mesh(me); bm.free()
so = face.modifiers.new('t', 'SOLIDIFY'); so.thickness = .09; so.offset = -1
tree = cKDTree(co[:, :2])
def surf(x, y): return co[tree.query((x, y))[1], 2]
def tube(points, r, mat, res=3):
    c = bpy.data.curves.new('c', 'CURVE'); c.dimensions = '3D'; c.bevel_depth = r; c.bevel_resolution = res; c.use_fill_caps = True
    s = c.splines.new('NURBS'); s.points.add(len(points) - 1); s.use_endpoint_u = True; s.order_u = 3
    for p, q in zip(s.points, points): p.co = (*q, 1)
    c.materials.append(mat); return link('tube', c)
def disc(x, y, z, r, h, mat, normal=(0, 0, 1), seg=64, bevel=.02):
    bpy.ops.mesh.primitive_cylinder_add(vertices=seg, radius=r, depth=h, location=(x, y, z)); o = bpy.context.object; o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector(normal))
    b = o.modifiers.new('b', 'BEVEL'); b.width = bevel; b.segments = 3; b.limit_method = 'ANGLE'; o.data.materials.append(mat); o.data.polygons.foreach_set('use_smooth', [True] * len(o.data.polygons)); return o
def torus(x, y, z, R, r, mat, normal=(0, 0, 1)):
    bpy.ops.mesh.primitive_torus_add(major_radius=R, minor_radius=r, major_segments=96, minor_segments=20, location=(x, y, z)); o = bpy.context.object; o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector(normal)); o.data.materials.append(mat); o.data.polygons.foreach_set('use_smooth', [True] * len(o.data.polygons)); return o
rim = [(x, y, surf(x, y) - .01) for x, y in hole]; rim.append(rim[0]); tube(rim, .035, DARK)
# mechanism behind the opening
zc = surf(*hc) if False else np.mean([p[2] for p in rim]); wall = disc(hc[0], hc[1], zc - 1.0, .6, .05, DARK)
for k, (dx, r, m) in enumerate([(-.42, .10, STEEL), (-.14, .075, BRASS), (.12, .13, STEEL), (.36, .07, COPPER), (.5, .05, DARK)]):
    a, b = (hc[0] + dx * .6, hc[1] + .85, zc - .62 - .08 * k), (hc[0] + dx, hc[1] - .85, zc - .5 - .05 * k)
    tube([a, b], r, m)
    for t in (.3, .5, .68): p = Vector(a).lerp(Vector(b), t); disc(*p, r * 1.5, .10, BRASS if k % 2 else DARK, Vector(b) - Vector(a))
for k in range(5):
    x = hc[0] - .5 + .22 * k; tube([(x, hc[1] + 1, zc - .8), (x + .25 * math.sin(k * 2), hc[1] + .2, zc - .28), (x - .2, hc[1] - .3, zc - .32), (x + .1, hc[1] - 1.1, zc - .8)], .028, [COPPER, DARK, COPPER, BRASS, DARK][k])
g = disc(hc[0] - .1, hc[1] - .05, zc - .33, .26, .09, BRASS); torus(hc[0] - .1, hc[1] - .05, zc - .27, .17, .025, DARK); disc(hc[0] - .1, hc[1] - .05, zc - .27, .07, .06, HOT)
for a in np.linspace(0, 2 * math.pi, 14, endpoint=False):
    bpy.ops.mesh.primitive_cube_add(size=.075, location=(hc[0] - .1 + .28 * math.cos(a), hc[1] - .05 + .28 * math.sin(a), zc - .33), rotation=(0, 0, a)); bpy.context.object.data.materials.append(BRASS)
# screws
for k in (337, 299, 280, 330, 436, 394, 364, 333, 251, 262):
    x, y = V[k][:2]; i = tree.query((x, y))[1]; n = Vector(nr[i]); p = Vector(co[i]); torus(*p, .062, .012, DARK, n); disc(*(p + n * .005), .05, .03, STEEL, n, 24, .01)
    c = disc(*(p + n * .022), .036, .004, DARK, n, 4, .001)
# --- eye
e = Vector((V[473][0], V[473][1], np.mean([V[k][2] for k in (263, 362, 386, 374)]) - .12))
look = Vector((-.08, 0, 1)).normalized()
bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=48, radius=.60, location=e - look * .44); o = bpy.context.object; o.data.materials.append(DARK); o.data.polygons.foreach_set('use_smooth', [True] * len(o.data.polygons))
f = e + look * .14
for R, r, m, off in [(.27, .035, STEEL, .0), (.215, .022, DARK, .03), (.165, .012, HOT, .03), (.12, .02, STEEL, .025)]: torus(*(f + look * off), R, r, m, look)
disc(*(f - look * .02), .25, .06, DARK, look)
bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=.15, location=f - look * .03); o = bpy.context.object; o.data.materials.append(LENS); o.data.polygons.foreach_set('use_smooth', [True] * len(o.data.polygons))
disc(*(f + look * .118), .022, .01, HOT, look)
# mouth: dark slot behind the lips
bpy.ops.mesh.primitive_cube_add(size=1, location=(10.5, -9.35, V[13][2] - 1.1)); o = bpy.context.object; o.scale = (1.7, .5, .1); o.data.materials.append(DARK)
# --- neck: cables and a piston between jaw and collar
for k in range(9):
    x = 10.3 + .26 * k; tube([(x, -10.2 + .12 * k, -1.0), (x + .06, -10.9 + .12 * k, -.75), (x - .25, -12, -1.1)], [.10, .06, .13][k % 3], [DARK, COPPER, STEEL][k % 3])
# --- hair: metal wires that follow the painted strands
hair = np.load('hair.npy', allow_pickle=True); hc0 = np.array([10.6, -5.2])
sets = {m.name: bpy.data.curves.new('hair_' + m.name, 'CURVE') for m in (WIRE, DARK, COPPER)}
for name, c in sets.items(): c.dimensions = '3D'; c.bevel_depth = .016; c.bevel_resolution = 2; c.materials.append(bpy.data.materials[name]); link('hair_' + name, c)
for q, lum in hair:
    q = q[::3]
    if len(q) < 4: continue
    x, y = q[:, 0] / 100, -q[:, 1] / 100; r = np.hypot((x - hc0[0]) / 6.4, (y - hc0[1]) / 5.4)
    z = -1.2 + 2.9 * np.sqrt(np.clip(1 - r ** 2, 0, 1)) + min(lum, 170) / 170 * .7 + rng.uniform(-.15, .15)
    near, j = tree.query(np.c_[x, y]); z = np.maximum(z, np.where(near < .08, co[j, 2] + .12, -9))
    k = 'copper' if rng.random() < .05 else 'dark' if lum < 45 or rng.random() < .08 else 'wire'
    s = sets[k].splines.new('NURBS'); s.points.add(len(q) - 1); s.use_endpoint_u = True; s.order_u = 3; big = rng.choice([.7, 1, 1.4, 2.6], p=[.35, .4, .2, .05])
    for p, X, Y, Z, t in zip(s.points, x, y, z, np.linspace(0, 1, len(q))): p.co = (X, Y, Z, 1); p.radius = big * (.45 + .55 * math.sin(math.pi * min(max(t, .08), .92)))
# --- light: key from the upper left as in the painting, cold rim on the right
def area(loc, to, size, power, col, sy=None):
    l = bpy.data.lights.new('l', 'AREA'); l.size = size; l.energy = power; l.color = col
    if sy: l.shape = 'RECTANGLE'; l.size_y = sy
    o = link('l', l); o.location = loc; o.rotation_mode = 'QUATERNION'; o.rotation_quaternion = (Vector(to) - Vector(loc)).to_track_quat('-Z', 'Y')
at = (11.5, -7, 0)
area((3, 1.5, 11), at, 4, 1150, (1, .87, .70)); area((21, -3, 1.5), at, 2.2, 900, (.62, .80, 1), 8); area((12, -9, 16), at, 7, 210, (1, .9, .78)); area((13, 5, 2), at, 5, 450, (1, .93, .84), 1.5)
world = bpy.data.worlds.new('w'); sc.world = world; world.use_nodes = True; world.node_tree.nodes['Background'].inputs[0].default_value = (.03, .028, .024, 1); world.node_tree.nodes['Background'].inputs[1].default_value = 1
# --- camera: exactly the painting's frame, x 880-1720, y 20-1180
x0, y0, x1, y1 = 880, 20, 1720, 1180
cam = bpy.data.cameras.new('c'); cam.type = 'ORTHO'; cam.ortho_scale = max(x1 - x0, y1 - y0) / 100; co_ = link('cam', cam); co_.location = ((x0 + x1) / 200, -(y0 + y1) / 200, 30); sc.camera = co_
sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = 24 if fast else 160; sc.cycles.use_denoising = True; sc.render.film_transparent = True
sc.render.resolution_x, sc.render.resolution_y = x1 - x0, y1 - y0; sc.render.resolution_percentage = 60 if fast else 100
sc.view_settings.view_transform = 'AgX'; sc.view_settings.look = 'AgX - Medium High Contrast'; sc.render.image_settings.file_format = 'PNG'; sc.render.image_settings.color_mode = 'RGBA'; sc.render.filepath = '/root/work/robot/robot.png'
bpy.ops.render.render(write_still=True)
