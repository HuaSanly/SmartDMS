"""米制座舱模型。曲面在 CPU 上采样一次，渲染和落点使用同一套解析面。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import numpy as np

DriverSide = Literal["left", "right"]
TORSO_PIVOT = np.array([0., -.14, -.07])
NECK_PIVOT = np.array([0., .165, -.052])
HEAD_PIVOT = np.array([0., .252, -.046])
HEAD_REF = np.array([0., .355, -.040])
EYE_Y = .365
MOUTH_Y = .29
EYE_X = .036
EYE_Z = -.04 + .116*np.sqrt(1-(EYE_X/.097)**2)+.005*np.exp(-(EYE_X/.022)**2)
EYES_BIND = np.array([0., EYE_Y, EYE_Z])
SHOULDER_L = np.array([-.160, .082, -.058])
SHOULDER_R = np.array([.160, .082, -.058])
UPPER_ARM_LEN = .265
FOREARM_LEN = .245
WHEEL_GRIP_L = np.array([-.152, .126, .280])
WHEEL_GRIP_R = np.array([.152, .126, .280])
DOME = np.array([0., .30, .02])
DOME_RADIUS = 1.28


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


@dataclass(frozen=True)
class Panel:
    center: np.ndarray
    u: np.ndarray
    v: np.ndarray
    normal: np.ndarray
    bow: float

    def point(self, u, v):
        u, v = np.broadcast_arrays(u, v)
        return (self.center + u[..., None] * self.u + v[..., None] * self.v
                + (self.bow * (1 - u ** 2))[..., None] * self.normal)

    def facing(self, u):
        return unit(-self.normal + (2 * -self.bow * u / (self.u @ self.u)) * self.u)


@lru_cache(maxsize=4)
def panels(side: DriverSide = "left", visual_mirror: bool = False):
    if side not in ("left", "right"):
        raise ValueError("驾驶位必须是 left 或 right")
    mirror = np.array([-1 if visual_mirror or side == "right" else 1, 1, 1])
    result = {}
    # 精确对齐真实左舵保时捷 Boxster 987.2 敞篷座舱（主驾 x=0，中控 x=+0.345，副驾 x=+0.69）。
    for name, center, u, v, bow in (
        ("road_ahead", (.345, .335, .495), (.595, 0, 0), (0, .138, -.162), .040),
        ("instrument_cluster", (0, .195, .585), (.14, 0, 0), (0, .048, .014), .010),
        ("center_console", (.345, .082, .485), (.105, 0, 0), (0, .072, .022), 0),
        ("rearview_mirror", (.345, .425, .435), (.085, 0, -.005), (0, .026, 0), .003),
        ("left_mirror", (-.495, .240, .520), (.072, 0, -.026), (0, .044, 0), 0),
        ("right_mirror", (1.185, .240, .520), (.072, 0, .026), (0, .044, 0), 0),
        ("lap_phone_zone", (.02, -.13, .22), (.11, 0, 0), (0, .04, .085), 0),
        ("passenger_side", (.72, .14, .34), (.14, 0, -.06), (0, .12, 0), 0),
    ):
        if side == "right" and name in ("left_mirror", "right_mirror"):
            name = "left_mirror" if name == "right_mirror" else "right_mirror"
        result[name] = Panel(center * mirror, u * mirror, v * mirror,
                             unit(np.cross(u, v)) * mirror, bow)
    return result


@dataclass
class Mesh:
    """局部顶点与索引供多个通道复用。lines 为独立的线段对。"""

    name: str
    group: str
    vertices: np.ndarray
    normals: np.ndarray
    triangles: np.ndarray
    lines: np.ndarray
    weights: np.ndarray | None = None
    ao: np.ndarray | None = None


def surface(name, group, points, *, rows=(), cols=()):
    h, w = points.shape[:2]
    ids = np.arange(h * w, dtype=np.uint32).reshape(h, w)
    a, b, c, d = ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1]
    faces = np.stack((a, b, c, a, c, d), axis=-1)
    rings = ids[list(rows), :]
    struts = ids[:, list(cols)].T
    lines = [np.stack((curve[:, :-1], curve[:, 1:]), axis=-1).ravel()
             for curve in (rings, struts)]
    dy, dx = np.gradient(points, axis=(0, 1))
    normals = unit(np.cross(dx, dy))
    return Mesh(name, group, points.reshape(-1, 3), normals.reshape(-1, 3),
                faces.ravel(), np.concatenate(lines))


def paths(name, group, curves):
    curves = [np.asarray(curve) for curve in curves]
    vertices = np.concatenate(curves)
    ids = np.arange(len(vertices), dtype=np.uint32)
    segments = np.stack((ids[:-1], ids[1:]), axis=1)
    segments = np.delete(segments, np.cumsum([len(c) for c in curves[:-1]], dtype=int) - 1, axis=0)
    return Mesh(name, group, vertices, np.tile((0., 1., 0.), (len(vertices), 1)),
                np.empty(0, np.uint32), segments.ravel())


def closed_loft(name, group, rings):
    """首尾封口，共用环缝顶点，沿周向周期差分法线。"""
    h, w = rings.shape[:2]
    ids = np.arange(h*w, dtype=np.uint32).reshape(h, w)
    a, b = ids[:-1], np.roll(ids[:-1], -1, axis=1)
    d, c = ids[1:], np.roll(ids[1:], -1, axis=1)
    sides = np.stack((a, b, c, a, c, d), -1)
    bottom = np.stack((a[0], np.full(w, h*w), b[0]), -1)
    top = np.stack((d[-1], c[-1], np.full(w, h*w+1)), -1)
    centers = rings[[0, -1]].mean(axis=1)
    dx = np.roll(rings, -1, axis=1) - np.roll(rings, 1, axis=1)
    dy = np.gradient(rings, axis=0)
    dy[0] += rings[0]-centers[0]
    dy[-1] += centers[1]-rings[-1]
    normals = unit(np.cross(dx, dy))
    caps = unit(np.cross(rings[:, 1]-rings[:, 0], rings[:, w//2]-rings[:, 0]))
    return Mesh(name, group, np.vstack((rings.reshape(-1, 3), centers)),
                np.vstack((normals.reshape(-1, 3), -caps[0], caps[-1])),
                np.concatenate((sides.ravel(), bottom.ravel(), top.ravel())).astype(np.uint32),
                np.empty(0, np.uint32))


def rounded_box(name, group, center, half, radius, axes=np.eye(3)):
    """六面共用圆角边界，局部坐标轴也适用于倾斜的屏幕和方向盘辐条。"""
    half = np.asarray(half)
    inner = half-radius
    coords = [np.r_[np.linspace(-r, -i, 5), np.linspace(i, r, 5)] for r, i in zip(half, inner)]
    faces = []
    for k in range(3):
        for sign in (-1, 1):
            x, y = np.meshgrid(coords[(k+1)%3], coords[(k+2)%3])
            p = np.roll(np.stack((x, y, np.full_like(x, sign*half[k])), -1), k+1, axis=2)
            q = np.clip(p, -inner, inner)
            n = unit(p-q)
            face = surface(name, group, center + (q+radius*n) @ axes.T)
            face.normals = n.reshape(-1, 3) @ axes.T
            if sign < 0:
                face.triangles = face.triangles.reshape(-1, 3)[:, ::-1].ravel()
            faces.append(face)
    return Mesh(name, group, np.vstack([f.vertices for f in faces]),
                np.vstack([f.normals for f in faces]),
                np.concatenate([f.triangles+i*x.size for i, f in enumerate(faces)]),
                np.empty(0, np.uint32))


def barrel(name, group, start, end, radius):
    axis = np.subtract(end, start)
    ref = [0., 1., 0.] if abs(unit(axis)[1]) < .9 else [1., 0., 0.]
    right = unit(np.cross(ref, axis))
    up = np.cross(unit(axis), right)
    t = np.arange(32)*np.pi/16
    ring = radius*(np.cos(t)[:, None]*right + np.sin(t)[:, None]*up)
    return closed_loft(name, group, np.array([start+s*axis+scale*ring for s, scale in
                                              ((0, .86), (.04, 1), (.96, 1), (1, .86))]))


def smoothstep(a, b, x):
    t = np.clip((x-a)/(b-a), 0, 1)
    return t*t*(3-2*t)


def avatar():
    # 单一闭合截面序列。前侧下巴比咽喉更早随头转动。
    profile = np.array([
        (-.22,.126,.076,-.070), (-.19,.146,.09,-.065), (-.08,.165,.101,-.058),
        (.035,.190,.112,-.058), (.075,.204,.108,-.062), (.105,.199,.095,-.065),
        (.125,.180,.084,-.065), (.145,.124,.066,-.059), (.16,.083,.057,-.054),
        (.178,.061,.051,-.051), (.202,.050,.048,-.049), (.224,.047,.047,-.048),
        (.241,.048,.052,-.044), (.25,.05,.065,-.034), (.26,.055,.079,-.024),
        (.28,.066,.087,-.022), (.31,.078,.094,-.029), (.34,.085,.100,-.037),
        (.38,.088,.103,-.04), (.407,.086,.098,-.044), (.432,.079,.09,-.047),
        (.45,.068,.077,-.049), (.465,.052,.059,-.05), (.476,.032,.037,-.05),
        (.481,.015,.018,-.05), (.482,.005,.006,-.05)])
    y = np.linspace(-.22, .482, 136)[:, None]
    # 立方 Hermite 插值保持肩颈、颅顶切线连续。
    knots = profile[:, 0]
    i = np.searchsorted(knots, y, side="right").clip(1, len(knots)-1)-1
    span = knots[i+1]-knots[i]
    t = (y-knots[i])/span
    def sample(values):
        slopes = np.gradient(values, knots)
        return (values[i] + (values[i+1]-values[i])*t*t*(3-2*t)
                + span*t*(1-t)*((1-t)*slopes[i]-t*slopes[i+1]))
    rx, rz, z0 = map(sample, profile.T[1:])
    a = np.arange(96)*np.pi/48
    front = np.maximum(0., np.cos(a))**3
    x = rx*np.sin(a)
    z = z0 + rz*np.cos(a)
    def mound(cx, cy, sx, sy):
        return np.exp(-((abs(x)-cx)/sx)**2 - ((y-cy)/sy)**2)
    sockets = mound(.036,.365,.025,.014)
    collar = mound(.048,.146,.065,.019)
    z += front*(.022*mound(0,.331,.016,.024) + .012*mound(.045,.332,.026,.025)
                + .009*mound(.033,.393,.035,.013) - .007*sockets
                + .007*mound(0,.273,.035,.015) + .006*collar
                + .008*mound(.085,.058,.068,.057))
    x += .012*np.sin(a)**17*np.exp(-((y-.345)/.026)**2)
    mesh = closed_loft("avatar", "ceramic", np.stack(np.broadcast_arrays(x, y, z), -1))
    x, y, z = mesh.vertices.T
    torso = 1-smoothstep(.145, .205, y)
    jaw = smoothstep(0., .05, z)
    # 两端缓入缓出，中段保持匀速，避免大角度低头时颈后局部权重梯度过大。
    t = np.clip((y-.205)/(.060-.009*jaw), 0., 1.)
    ramp = .15
    head = (t-.5*ramp + (np.maximum(ramp-t,0)**2
                         - np.maximum(t-1+ramp,0)**2)/(2*ramp))/(1-ramp)
    head = np.clip(head, 0., 1.)
    mesh.weights = np.column_stack((torso, 1-torso-head, head))
    mesh.ao = np.clip(1 - .24*mound(0,.24,.065,.021) - .23*mound(0,.16,.084,.026)
                      - .23*mound(.036,.365,.031,.017) - .18*mound(.085,.342,.017,.033)
                      - .22*smoothstep(.08,.22,-y), .55, 1.)
    return mesh


def facial_details():
    # 去“黑眼罩”化：保留克制纤细的眉弓轮廓装饰条与精致眼嘴开口。
    a, v = np.meshgrid(np.linspace(-.82, .82, 57), np.linspace(-1, 1, 9))
    y = EYE_Y + .022 + .0042*v*(1-.55*(a/.82)**4) - .006*a*a
    x = .095*np.sin(a)
    z = -.04 + (.109-.001*v*v)*np.cos(a) + .005*np.exp(-(a/.24)**2)
    yield surface("visor", "visor", np.stack((x, y, z), -1))
    for name, cx in (("eye_left", -EYE_X), ("eye_right", EYE_X), ("mouth", 0.)):
        t, v = np.meshgrid(np.linspace(-1, 1, 45), np.linspace(-1, 1, 11))
        if name == "mouth":
            x = .024*t
            y = .014*v*np.sqrt(1-.997*t*t)
            z = .0705-9*x*x+.003*v*v
        else:
            x = cx+.021*t
            y = .0056*v*(1-.93*t*t)+.0008*t*np.sign(cx)
            z = -.04+.1125*np.sqrt(1-(x/.097)**2)+.0045*np.exp(-(x/.022)**2)
        yield surface(name, "face_detail", np.stack((x, y, z), -1))


def limb_tube(name, group, spine, radii, *, weights_fn=None):
    """沿三维中心线放样闭合光滑管体，用于腿部和无缝蒙皮双臂。"""
    spine = np.asarray(spine, dtype=float)
    radii = np.asarray(radii, dtype=float)
    tangents = unit(np.gradient(spine, axis=0))
    ref = np.array([0.0, 1.0, 0.0])
    rings = []
    t = np.arange(32) * np.pi / 16.0
    ct, st = np.cos(t), np.sin(t)
    prev_right = None
    for idx, (pt, tan_v, rad) in enumerate(zip(spine, tangents, radii)):
        if prev_right is None:
            r0 = ref if abs(tan_v[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
            right = unit(np.cross(r0, tan_v))
        else:
            right = prev_right - (prev_right @ tan_v) * tan_v
            if np.linalg.norm(right) < 1e-6:
                right = unit(np.cross(ref, tan_v))
            else:
                right = unit(right)
        prev_right = right
        up = np.cross(tan_v, right)
        rx, ry = (rad, rad) if np.ndim(rad) == 0 else (rad[0], rad[1])
        ring = pt + (rx * ct)[:, None] * right + (ry * st)[:, None] * up
        rings.append(ring)
    mesh = closed_loft(name, group, np.asarray(rings))
    if weights_fn is not None:
        mesh.weights = weights_fn(mesh.vertices)
    return mesh


def driver_arms_and_hands():
    """在绑定局部空间 (+Z 沿臂轴) 构造无缝 3 骨蒙皮双臂与雕塑手掌。"""
    l1, l2 = UPPER_ARM_LEN, FOREARM_LEN
    total = l1 + l2
    s_knots = np.array([-.042, -.020, .0, .065, .145, .235, l1, l1+.055, l1+.145, total-.03, total])
    r_knots = np.array([
        (.026, .028), (.050, .054), (.054, .058), (.046, .048), (.043, .045),
        (.038, .039), (.037, .037), (.040, .039), (.035, .033), (.029, .026), (.027, .024),
    ])
    s = np.linspace(s_knots[0], s_knots[-1], 48)
    rx = np.interp(s, s_knots, r_knots[:, 0])
    ry = np.interp(s, s_knots, r_knots[:, 1])
    spine = np.column_stack((np.zeros_like(s), np.zeros_like(s), s))
    radii = np.column_stack((rx, ry))

    def arm_weights(verts):
        z = verts[:, 2]
        w_fore = smoothstep(l1 - .046, l1 + .046, z)
        w_upper = np.clip(1.0 - w_fore, 0.0, 1.0)
        return np.column_stack((np.zeros_like(z), w_upper, w_fore))

    for name in ("arm_left", "arm_right"):
        arm = limb_tube(name, "driver_arm", spine, radii, weights_fn=arm_weights)
        z = arm.vertices[:, 2]
        arm.ao = np.clip(
            0.94 - 0.16 * np.exp(-((z - l1) / 0.045) ** 2) - 0.12 * smoothstep(0.04, -0.04, z),
            0.65, 1.0,
        )
        yield arm

    # 雕塑感握持手掌（局部原点在腕关节，+Z 指向指尖，+Y 指向手背，向内轻微弯曲握住方向盘）。
    for side, name in ((-1.0, "hand_left"), (1.0, "hand_right")):
        h_spine = np.array([
            (0.0, 0.0, -.016),
            (0.0, 0.0, .010),
            (-side * .003, .003, .042),
            (-side * .010, -.004, .072),
            (-side * .020, -.016, .092),
            (-side * .024, -.026, .096),
        ])
        h_radii = np.array([
            (.023, .019), (.027, .018), (.033, .016), (.032, .014), (.026, .012), (.014, .008),
        ])
        hand = limb_tube(name, "driver_hand", h_spine, h_radii)
        # 补上拇指弧形握持脊，让手掌从正脸与左斜视角都显得自然完整。
        th_spine = np.array([
            (-side * .014, -.002, .018),
            (-side * .030, -.009, .040),
            (-side * .034, -.017, .058),
            (-side * .026, -.022, .066),
        ])
        th_radii = np.array([(.013, .012), (.012, .011), (.010, .009), (.007, .007)])
        thumb = limb_tube(name + "_thumb", "driver_hand", th_spine, th_radii)
        n_h = len(hand.vertices)
        merged = Mesh(
            name, "driver_hand",
            np.vstack((hand.vertices, thumb.vertices)),
            np.vstack((hand.normals, thumb.normals)),
            np.concatenate((hand.triangles, thumb.triangles + np.uint32(n_h))),
            np.empty(0, np.uint32),
        )
        merged.ao = np.full(len(merged.vertices), 0.92, dtype=np.float32)
        yield merged


def driver_seated_lower():
    """完整坐姿下半身：骨盆、贴合桶椅坐垫的大腿、伸入脚坑的小腿与运动驾驶鞋。"""
    # 骨盆与腰臀衔接躯干下端，稳稳落入保时捷真皮座椅坐垫。
    yield rounded_box("pelvis", "driver_trousers", (0.0, -.255, -.025), (.155, .076, .118), .068)
    for side, tag in ((-1.0, "left"), (1.0, "right")):
        # 大腿（从髋部沿跑车坐垫微倾至膝盖）+ 小腿（从膝盖斜入脚坑踏板区）一体化连续放样。
        leg_spine = np.array([
            (side * .088, -.255, .005),
            (side * .096, -.236, .125),
            (side * .108, -.208, .255),
            (side * .114, -.198, .350),   # 膝盖
            (side * .110, -.270, .405),
            (side * .104, -.385, .468),
            (side * .100, -.495, .522),   # 脚踝
        ])
        leg_radii = np.array([
            (.082, .076), (.076, .072), (.066, .064),
            (.057, .057),
            (.053, .055), (.046, .048), (.036, .038),
        ])
        leg = limb_tube(f"leg_{tag}", "driver_trousers", leg_spine, leg_radii)
        y = leg.vertices[:, 1]
        leg.ao = np.clip(0.74 + 0.24 * smoothstep(-.50, -.18, y), 0.68, 1.0)
        yield leg
        # 简约流线驾驶鞋，落脚在踏板区。
        shoe_axes = np.column_stack((
            np.array([1.0, 0.0, 0.0]),
            unit(np.array([0.0, .86, .51])),
            unit(np.array([0.0, -.51, .86])),
        ))
        shoe = rounded_box(f"shoe_{tag}", "driver_shoe", (side * .100, -.515, .568), (.046, .034, .098), .028, shoe_axes)
        shoe.ao = np.full(len(shoe.vertices), 0.72, dtype=np.float32)
        yield shoe


def steering():
    center = np.array([0., .158, .322])
    up = unit(np.array([0., 1., .34]))
    right = np.array([1., 0., 0.])
    axis = np.cross(right, up)
    basis = np.column_stack((right, up, axis))
    a, b = np.meshgrid(np.arange(96)*np.pi/48, np.arange(24)*np.pi/12)
    r = .158+.019*np.cos(b)
    grip = np.stack((r*np.cos(a), r*np.sin(a), .019*np.sin(b)), -1)
    # 双向周期索引保证握圈横截面和圆周均无开口。
    ids = np.arange(a.size, dtype=np.uint32).reshape(a.shape)
    across = np.roll(ids, -1, axis=1)
    above = np.roll(ids, -1, axis=0)
    diagonal = np.roll(above, -1, axis=1)
    faces = np.stack((ids, across, diagonal, ids, diagonal, above), -1)
    normals = np.stack((np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)), -1)
    yield Mesh("wheel", "leather", center+grip.reshape(-1, 3) @ basis.T,
               normals.reshape(-1, 3) @ basis.T, faces.ravel(), np.empty(0, np.uint32))
    for i, angle in enumerate((.81, np.pi-.81, 4.14, 3*np.pi-4.14)):
        radial = np.cos(angle)*right+np.sin(angle)*up
        tangent = np.cross(axis, radial)
        yield barrel(f"wheel_band_{i}", "trim", center+.158*radial-.004*tangent,
                     center+.158*radial+.004*tangent, .0196)
    for i, angle in enumerate((.12, np.pi-.12, 1.5*np.pi)):
        radial = right*np.cos(angle)+up*np.sin(angle)
        axes = np.column_stack((radial, np.cross(axis, radial), axis))
        yield rounded_box(f"spoke_{i}", "trim", center+.094*radial, (.066,.018,.012), .008, axes)
    yield rounded_box("hub", "leather", center-.012*axis, (.065,.052,.033), .027, basis)
    yield rounded_box("hub_rim", "metal", center-.036*axis, (.061,.047,.007), .006, basis)
    yield rounded_box("hub_pad", "leather", center-.043*axis, (.057,.043,.010), .009, basis)
    yield rounded_box("hub_inlay", "metal", center-.054*axis, (.023,.005,.002), .0018, basis)
    yield rounded_box("hub_cap", "trim", center+.024*axis, (.052,.038,.012), .011, basis)
    yield rounded_box("hub_badge", "metal", center+.036*axis, (.019,.004,.002), .0019, basis)
    for side in (-1, 1):
        yield barrel(f"paddle_{side}", "metal", (side*.108,.124,.352), (side*.108,.193,.376), .009)
    yield barrel("column", "leather", center, (0., .013, .682), .031)
    yield barrel("column_sleeve", "trim", (0.,.091,.49), (0.,.027,.65), .035)
    yield barrel("collar", "metal", (0.,.114,.425), (0.,.111,.434), .044)


def seating():
    for i, sign in enumerate((-1, 1)):
        yield barrel(f"bolster_{i}", "leather", (sign*.195,-.184,-.098), (sign*.175,.135,-.163), .046)
        yield barrel(f"seat_piping_{i}", "trim", (sign*.213,-.184,-.062), (sign*.193,.135,-.127), .003)
    yield rounded_box("cushion", "leather", (0.,-.276,.008), (.226,.066,.255), .056)
    yield rounded_box("seat_base", "dash", (0.,-.36,-.003), (.18,.05,.195), .028)
    for side in (-1, 1):
        yield barrel(f"post_{side}", "metal", (.055*side,.167,-.218), (.055*side,.31,-.226), .009)
        yield rounded_box(f"thigh_{side}", "leather", (.192*side,-.232,.036), (.042,.053,.203), .04)
    for name, profile in (
        ("seat", [(-.29,.16,.065,-.15),(-.23,.218,.098,-.16),(-.08,.233,.08,-.188),
                  (.04,.226,.075,-.207),(.15,.203,.061,-.223),(.207,.155,.052,-.233),
                  (.215,.116,.042,-.234)]),
        ("headrest", [(.235,.075,.03,-.232),(.25,.112,.048,-.232),(.274,.119,.055,-.234),
                      (.392,.112,.05,-.245),(.414,.087,.04,-.246),(.419,.061,.03,-.246)]),
    ):
        a = np.arange(64)*np.pi/32
        rings = []
        for y, rx, rz, center in profile:
            bolster = .087*np.sin(a)**6 if name == "seat" else 0
            rings.append(np.column_stack((rx*np.sin(a), np.full_like(a, y),
                                          center+rz*np.cos(a)+bolster)))
        mesh = closed_loft(name, "leather", np.array(rings))
        x, y, z = mesh.vertices.T
        mesh.ao = 1-.36*np.exp(-((abs(x)-.145)/.043)**2)-.22*np.exp(-((y+.18)/.056)**2)
        yield mesh


def cabin_panels(driver_side, visual_mirror):
    for name, panel in panels(driver_side, visual_mirror).items():
        # 屏幕、镜壳的朝向和凹面共用视线分区基底。
        u, v = np.meshgrid(np.linspace(-1, 1, 49), np.linspace(-1, 1, 9))
        mesh = surface(name, "glass", panel.point(u, v), rows=(0, 8), cols=(0, 48))
        mesh.normals = panel.facing(u.ravel()[:, None])
        yield mesh
        if name in ("lap_phone_zone", "passenger_side"):
            continue
        if name == "road_ahead":
            for i, side in enumerate((-1, 1)):
                yield barrel(f"pillar_{i}", "trim", panel.point(side, -1), panel.point(side, 1), .023)
                yield barrel(f"pillar_foot_{i}", "dash", panel.point(side,-1),
                             panel.point(side*.84,-1)-[0,.149,.22], .024)
            arc = np.arange(24)*np.pi/12
            header = panel.point(np.linspace(-1,1,49), 1)
            section = .014*np.column_stack((arc*0, np.cos(arc), np.sin(arc)))
            yield closed_loft("roof_header", "trim", header[:,None,:]+section)
            continue
        # 倒角包边在玻璃四周闭合，玻璃背板沿同一解析面内缩。
        axes = np.column_stack((unit(panel.u), unit(panel.v), panel.normal))
        hw, hh = np.linalg.norm(panel.u), np.linalg.norm(panel.v)
        depth = .016 if "mirror" in name else .011
        side = panel.center + panel.normal*depth
        for i, sign in enumerate((-1, 1)):
            yield rounded_box(f"{name}_rail_{i}", "trim", side+sign*(hh+.005)*axes[:,1],
                              (hw+.011, .006, depth+.004), .005, axes)
            yield rounded_box(f"{name}_bezel_{i}", "trim", side+sign*(hw+.005)*axes[:,0],
                              (.006, hh+.007, depth+.004), .005, axes)
        backing = surface(name+"_glass_back", "mirror" if "mirror" in name else "display",
                          panel.point(u, v)+panel.normal*.001)
        backing.normals = mesh.normals
        backing.ao = 1-.28*(u.ravel()**8 + v.ravel()**8)
        yield backing
        if "mirror" in name:
            if name == "rearview_mirror":
                base = panel.point(0, 1)+panel.normal*depth
                windshield = panels(driver_side, visual_mirror)["road_ahead"]
                end = windshield.point((base[0]-windshield.center[0])/windshield.u[0], 1)
            else:
                base = panel.point(0, -1)+panel.normal*depth
                sign = np.sign(base[0])
                end = np.array([sign*(.343 if abs(base[0]) < .6 else .882), .081, .735])
            yield barrel(name+"_stalk", "dash", base, end, .013)
        else:
            yield rounded_box(name+"_mount", "trim", panel.point(0,-1)+panel.normal*.022,
                              (.035,.01,.023), .009, axes)


def driver_behavior_props():
    """程序化构建极简影棚雕塑感行为道具（手机、水杯、香烟、食物块）。"""
    # 1. 实体手机（局部原点在机身中心，X 宽、Y 长、Z 厚）。
    phone = rounded_box("hand_phone", "driver_prop", (0.0, 0.0, 0.0), (.036, .072, .0055), .0045)
    phone.ao = np.full(len(phone.vertices), 0.94, dtype=np.float32)
    yield phone

    # 2. 简约随行水杯/水瓶（沿 +Y 伸展，原点位于手掌握持中段）。
    t = np.arange(28) * 2.0 * np.pi / 28.0
    ct, st = np.cos(t), np.sin(t)
    cup_profile = (
        (-.058, .021), (-.052, .026), (.012, .028), (.036, .027),
        (.052, .021), (.064, .017), (.067, .014),
    )
    cup_rings = np.array([
        np.column_stack((r * ct, np.full_like(t, y), r * st))
        for y, r in cup_profile
    ])
    cup = closed_loft("prop_cup", "driver_prop", cup_rings)
    cup.ao = np.clip(0.84 + 0.14 * smoothstep(-.06, .06, cup.vertices[:, 1]), 0.80, 1.0)
    yield cup
    cup_cap = barrel("prop_cup_cap", "driver_prop", (0.0, .063, 0.0), (0.0, .079, 0.0), .0175)
    cup_cap.ao = np.full(len(cup_cap.vertices), 0.92, dtype=np.float32)
    yield cup_cap

    # 3. 香烟（沿 +Z 伸展：滤嘴在负向靠近嘴角、白烟身居中、余烬端朝向外侧）。
    cig_filter = barrel("prop_cigarette_filter", "driver_prop", (0.0, 0.0, -.026), (0.0, 0.0, -.002), .0054)
    cig_filter.ao = np.full(len(cig_filter.vertices), 0.94, dtype=np.float32)
    yield cig_filter
    cig_body = barrel("prop_cigarette_body", "driver_prop", (0.0, 0.0, -.002), (0.0, 0.0, .056), .0052)
    cig_body.ao = np.full(len(cig_body.vertices), 0.96, dtype=np.float32)
    yield cig_body
    cig_tip = barrel("prop_cigarette_tip", "driver_prop", (0.0, 0.0, .056), (0.0, 0.0, .064), .0051)
    cig_tip.ao = np.full(len(cig_tip.vertices), 1.0, dtype=np.float32)
    yield cig_tip

    # 4. 简约食物小食/汉堡块（上下圆润面包 + 夹心层，辨识度清晰且不失影棚质感）。
    food_bun = rounded_box("prop_food", "driver_prop", (0.0, 0.0, 0.0), (.038, .023, .036), .016)
    food_bun.ao = np.clip(0.84 + 0.14 * smoothstep(-.02, .02, food_bun.vertices[:, 1]), 0.80, 1.0)
    yield food_bun
    food_fill = rounded_box("prop_food_filling", "driver_prop", (0.0, -.001, 0.0), (.039, .0075, .037), .0055)
    food_fill.ao = np.full(len(food_fill.vertices), 0.88, dtype=np.float32)
    yield food_fill


@lru_cache(maxsize=4)
def build_geometry(driver_side: DriverSide = "left", visual_mirror: bool = False) -> tuple[Mesh, ...]:
    assets = []
    add = assets.append
    assets.extend(seating())
    assets.extend(steering())
    add(avatar())
    assets.extend(facial_details())
    assets.extend(driver_arms_and_hands())
    assets.extend(driver_seated_lower())
    assets.extend(driver_behavior_props())

    # 车身按左舵原型建模，最后只镜像一次。仪表台沿车宽弯向两端。
    for name, group, y0, dy, depth, radius in (
        ("dashboard", "dash", -.036, .108, .099, .034),
        ("dash_pad", "leather", .085, .023, .103, .021),
        ("dash_seam", "display", .058, .011, .101, .009),
        ("dash_satin", "metal", .048, .003, .102, .0028),
    ):
        rail = rounded_box(name, group, (.27,y0,.768), (.665,dy,depth), radius)
        x, y, z = rail.vertices.T
        z -= .125*(x-.27)**2
        rail.normals[:, 0] += .25*(x-.27)*rail.normals[:, 2]
        rail.normals = unit(rail.normals)
        rail.ao = .63+.37*smoothstep(-.13,.12,y)
        add(rail)
    add(rounded_box("binnacle", "dash", (0,.213,.693), (.166,.018,.056), .017))
    add(rounded_box("tunnel", "dash", (.326,-.211,.242), (.119,.151,.484), .048))
    add(rounded_box("armrest", "leather", (.326,-.041,-.005), (.112,.042,.196), .04))
    add(rounded_box("armrest_base", "dash", (.326,-.066,-.005), (.107,.032,.191), .027))
    add(rounded_box("console_support", "trim", (.319,.007,.647), (.031,.052,.066), .014))
    add(rounded_box("console_inlay", "trim", (.326,-.058,.334), (.105,.015,.113), .012))
    add(rounded_box("charging_tray", "display", (.326,-.045,.334), (.099,.008,.106), .007))
    add(barrel("dial_ring", "metal", (.326,-.04,.313), (.326,-.018,.313), .034))
    add(barrel("dial_pad", "leather", (.326,-.018,.313), (.326,-.014,.313), .029))
    add(rounded_box("display_mount", "dash", (0.,.106,.692), (.145,.059,.026), .023))
    for i, sign in enumerate((-1, 1)):
        add(rounded_box(f"sill_{i}", "dash", (.27+sign*.623,-.284,.18), (.04,.064,.591), .035))
        vent_x = .27+sign*.47
        add(rounded_box(f"vent_{i}", "display", (vent_x,.029,.635), (.128,.018,.024), .015))
        add(rounded_box(f"blade_{i}", "metal", (vent_x,.03,.609), (.117,.003,.006), .002))
        add(rounded_box(f"demister_{i}", "display", (.27+sign*.38,.107,.789), (.13,.004,.013), .003))
        add(rounded_box(f"deflector_{i}", "trim", (.27+sign*.38,.111,.789), (.121,.002,.003), .0019))

    add(rounded_box("dash_reveal", "trim", (.27,.013,.872), (.624,.029,.008), .007))
    add(rounded_box("dash_strip", "metal", (.27,.028,.881), (.603,.002,.003), .0018))
    add(rounded_box("dash_lower", "leather", (.27,-.106,.766), (.648,.047,.111), .034))
    add(rounded_box("dash_bezel", "trim", (.27,-.022,.873), (.595,.006,.007), .005))
    add(rounded_box("footwell", "leather", (.27,-.37,.22), (.62,.028,.60), .025))

    t = np.linspace(0, 2*np.pi, 129)
    stage = closed_loft("stage", "floor", np.array([np.column_stack(
        (.27+r*np.sin(t[:-1]), np.full_like(t[:-1], y), .23+.83*r*np.cos(t[:-1])))
        for y, r in ((-.443,1.07),(-.433,1.095),(-.409,1.095),(-.402,1.085))]))
    x, _, z = stage.vertices.T
    stage.ao = 1-.41*np.exp(-(x/.36)**2-((z+.04)/.42)**2)-.3*np.exp(-((x-.34)/.2)**2-((z-.2)/.53)**2)
    add(stage)
    add(paths("rings", "floor", [np.column_stack(
        (.27+r*np.sin(t), np.full_like(t,-.401), .23+.83*r*np.cos(t))) for r in (.89,1.04)]))
    p_stage = closed_loft("porsche_stage", "porsche_floor", np.array([np.column_stack(
        (.345+r*np.sin(t[:-1]), np.full_like(t[:-1], y), .15+1.25*r*np.cos(t[:-1])))
        for y, r in ((-.725, 2.72), (-.715, 2.75), (-.688, 2.75), (-.683, 2.73))]))
    px, _, pz = p_stage.vertices.T
    p_stage.ao = 1 - .52*np.exp(-((px-.345)/1.05)**2 - ((pz-.16)/2.15)**2)
    add(p_stage)
    add(paths("porsche_rings", "porsche_floor", [np.column_stack(
        (.345+r*np.sin(t), np.full_like(t, -.681), .15+1.25*r*np.cos(t))) for r in (1.95, 2.45)]))
    arc = np.linspace(-1.25, 1.25, 81)
    add(paths("halo", "halo", [DOME + DOME_RADIUS*np.column_stack(
        (np.sin(arc)*np.cos(h), np.full_like(arc,np.sin(h)), np.cos(arc)*np.cos(h)))
        for h in (-.06, -.04)]))
    add(paths("wall", "cue", [np.column_stack((.61+.12*np.cos(arc),
                                               np.full_like(arc,h),.30+.42*np.sin(arc)))
                              for h in (.04,.14,.24,.34,.44)]))
    add(paths("phone", "cue", [[(-.042,-.073,0),(.042,-.073,0),(.042,.073,0),
                                (-.042,.073,0),(-.042,-.073,0)]]))
    # 单位圆盘供波纹与准星复用；单位锥沿 +Z 伸展成视线束。
    x, y = np.meshgrid([-1.,1.], [-1.,1.])
    add(surface("disc", "effect", np.stack((x, y, x*0), -1)))
    t, z = np.meshgrid(np.linspace(0, 2*np.pi, 33), [0.,1.])
    add(surface("beam", "effect", np.stack((np.cos(t), np.sin(t), z), -1)))

    if driver_side == "right" or visual_mirror:
        for mesh in assets:
            if mesh.group in ("effect", "ceramic", "visor", "face_detail", "driver_arm", "driver_hand", "driver_prop"):
                continue
            mesh.vertices[:, 0] *= -1
            mesh.normals[:, 0] *= -1
            mesh.triangles = mesh.triangles.reshape(-1, 3)[:, ::-1].ravel()
    assets.extend(cabin_panels(driver_side, visual_mirror))
    for mesh in assets:
        mesh.vertices = np.ascontiguousarray(mesh.vertices, np.float32)
        mesh.normals = np.ascontiguousarray(mesh.normals, np.float32)
        if mesh.weights is None:
            mesh.weights = np.zeros_like(mesh.vertices)
            mesh.weights[:, 0] = 1
        if mesh.ao is None:
            mesh.ao = np.ones(len(mesh.vertices))
        mesh.weights = np.asarray(mesh.weights, np.float32)
        mesh.ao = np.asarray(mesh.ao, np.float32)
    return tuple(assets)
