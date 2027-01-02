"""零外部依赖的轻量化 glTF 2.0 (.glb) 车模加载器（支持材质合批、金属清漆、透明分道与实例展开）。"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import struct
from typing import Any

import numpy as np

from .geometry import DriverSide, unit

DEFAULT_CAR_GLB = Path(__file__).resolve().parents[2] / "assets" / "cockpit" / "porsche_boxster_987.glb"

# Porsche Boxster 987.2 原模型为标准右手 glTF (+Y 上, +Z 前, +X 车左, 米制)。
# 经 X 取反转为座舱 (+X 车右, +Y 车顶, +Z 车前) 后，按主驾座椅中心平移对齐。
BOXSTER_SHIFT = np.array([0.345, -0.675, 0.145], dtype=np.float64)

_COMPONENT_DTYPES: dict[int, Any] = {
    5120: np.int8,
    5121: np.uint8,
    5122: np.int16,
    5123: np.uint16,
    5125: np.uint32,
    5126: np.float32,
}
_TYPE_COUNTS: dict[str, int] = {
    "SCALAR": 1,
    "VEC2": 2,
    "VEC3": 3,
    "VEC4": 4,
    "MAT4": 16,
}


@dataclass(frozen=True)
class CarMaterial:
    name: str
    slot: str
    color: tuple[float, float, float]
    alpha: float
    metallic: float
    roughness: float
    clearcoat: float
    emission: float
    transparent: bool


@dataclass
class CarSubMesh:
    """按材质合批后的整车静态子网格（极大减少 GPU Draw Call）。"""

    material: CarMaterial
    vertices: np.ndarray
    normals: np.ndarray
    ao: np.ndarray
    triangles: np.ndarray


def _srgb_from_linear(rgb: np.ndarray) -> tuple[float, float, float]:
    c = np.clip(rgb, 0.0, 1.0)
    srgb = np.where(c <= 0.0031308, c * 12.92, 1.055 * (c ** (1.0 / 2.4)) - 0.055)
    return tuple(float(v) for v in np.clip(srgb, 0.0, 1.0))


def _quat_to_mat4(q: list[float] | np.ndarray) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 0.0],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w), 0.0],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y), 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ], dtype=np.float64)


def _node_matrix(node: dict[str, Any]) -> np.ndarray:
    if "matrix" in node:
        return np.asarray(node["matrix"], dtype=np.float64).reshape(4, 4).T
    m = np.eye(4, dtype=np.float64)
    if "scale" in node:
        sx, sy, sz = (float(v) for v in node["scale"])
        m = np.diag([sx, sy, sz, 1.0]) @ m
    if "rotation" in node:
        m = _quat_to_mat4(node["rotation"]) @ m
    if "translation" in node:
        t = np.eye(4, dtype=np.float64)
        t[:3, 3] = np.asarray(node["translation"], dtype=np.float64)
        m = t @ m
    return m


def _read_accessor(gltf: dict[str, Any], blob: bytes, acc_idx: int) -> np.ndarray:
    acc = gltf["accessors"][acc_idx]
    bv = gltf["bufferViews"][acc["bufferView"]]
    comp_type = acc["componentType"]
    dtype = _COMPONENT_DTYPES[comp_type]
    count = int(acc["count"])
    ncomp = _TYPE_COUNTS[acc["type"]]
    offset = int(bv.get("byteOffset", 0)) + int(acc.get("byteOffset", 0))
    elem_bytes = np.dtype(dtype).itemsize * ncomp
    stride = int(bv.get("byteStride", 0)) or elem_bytes

    if stride == elem_bytes:
        arr = np.frombuffer(blob, dtype=dtype, count=count * ncomp, offset=offset)
        arr = arr.reshape((count,) if ncomp == 1 else (count, ncomp))
    else:
        raw = np.frombuffer(blob, dtype=np.uint8, count=stride * count, offset=offset)
        raw = raw.reshape(count, stride)[:, :elem_bytes]
        arr = np.frombuffer(np.ascontiguousarray(raw), dtype=dtype)
        arr = arr.reshape((count,) if ncomp == 1 else (count, ncomp))

    if acc.get("normalized", False):
        if comp_type == 5121:
            return arr.astype(np.float32) / 255.0
        if comp_type == 5123:
            return arr.astype(np.float32) / 65535.0
    return arr


def _compute_smooth_normals(verts: np.ndarray, tris: np.ndarray) -> np.ndarray:
    normals = np.zeros_like(verts, dtype=np.float64)
    if tris.size == 0:
        normals[:, 1] = 1.0
        return normals.astype(np.float32)
    f = tris.reshape(-1, 3)
    v0, v1, v2 = verts[f[:, 0]], verts[f[:, 1]], verts[f[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    np.add.at(normals, f[:, 0], fn)
    np.add.at(normals, f[:, 1], fn)
    np.add.at(normals, f[:, 2], fn)
    return unit(normals).astype(np.float32)


def _parse_material(mat: dict[str, Any] | None) -> CarMaterial:
    if not mat:
        return CarMaterial("default", "dash", (0.28, 0.31, 0.36), 1.0, 0.08, 0.58, 0.0, 0.0, False)
    name = str(mat.get("name") or "")
    lname = name.lower()
    pbr = mat.get("pbrMetallicRoughness") or {}
    base = np.asarray(pbr.get("baseColorFactor", [0.8, 0.8, 0.8, 1.0]), dtype=np.float64)
    color = _srgb_from_linear(base[:3])
    alpha = float(base[3])
    metallic = float(pbr.get("metallicFactor", 0.0))
    roughness = float(pbr.get("roughnessFactor", 0.55))

    exts = mat.get("extensions") or {}
    clearcoat = float((exts.get("KHR_materials_clearcoat") or {}).get("clearcoatFactor", 0.0))
    trans = float((exts.get("KHR_materials_transmission") or {}).get("transmissionFactor", 0.0))
    emissive = np.asarray(mat.get("emissiveFactor", [0.0, 0.0, 0.0]), dtype=np.float64)
    emission = float(np.clip(emissive.max(), 0.0, 1.0))

    alpha_mode = mat.get("alphaMode", "OPAQUE")
    is_glass = (
        trans > 0.15
        or alpha_mode == "BLEND"
        or alpha < 0.96
        or any(k in lname for k in ("glass", "windscreen", "windbreak", "clear ", "lens"))
    )
    # 语义槽映射：保留真实保时捷材质层次（外漆、主真皮、打孔座椅内衬、深炭饰件、拉丝金属、橡胶、细节原色与玻璃）。
    is_tan_unnamed = (
        not lname
        and color[0] > 0.42
        and color[0] > color[1] * 1.15
        and color[1] > color[2] * 1.25
    )
    is_detail_accent = (
        not lname
        and (
            (color[0] > 0.40 and color[1] < 0.28 and color[2] < 0.25)  # 红色卡钳/安全带卡扣/尾灯内胆
            or (color[0] > 0.65 and color[1] > 0.55 and color[2] < 0.42)  # 金色盾徽
            or (min(color) > 0.82)  # 白色五联表盘/灯碗反光面
        )
    )
    if is_glass:
        slot = "glass"
        if "windscreen" in lname or "windbreak" in lname:
            alpha = 0.16
            roughness = 0.08
        elif "tail" in lname or "stop" in lname:
            alpha = 0.42
            roughness = 0.14
        else:
            alpha = min(alpha, 0.24)
            roughness = min(roughness, 0.14)
    elif "green" in lname or "paint" in lname or (clearcoat > 0.5 and color[1] > color[0] * 1.1):
        slot = "paint"
        clearcoat = 0.88
        roughness = 0.20
        metallic = 0.36
    elif "seat insert" in lname:
        slot = "leather_insert"
        roughness = 0.80
        metallic = 0.0
        clearcoat = 0.0
    elif "tan" in lname or "leather" in lname or "seat" in lname or is_tan_unnamed:
        slot = "leather"
        roughness = 0.72
        metallic = 0.0
        clearcoat = 0.0
    elif "tyre" in lname or "rubber" in lname:
        slot = "rubber"
        roughness = 0.90
        metallic = 0.0
        clearcoat = 0.0
    elif is_detail_accent:
        slot = "original"
        roughness = float(np.clip(roughness, 0.18, 0.65))
        clearcoat = 0.25 if color[0] > 0.40 and color[1] < 0.28 else 0.0
    elif "silver" in lname or "chrome" in lname or "metal" in lname or "hoop" in lname or metallic > 0.55:
        slot = "metal"
        metallic = 0.78
        roughness = 0.24
        clearcoat = 0.0
    elif "trim" in lname or "black" in lname or max(color) < 0.22:
        slot = "trim"
        roughness = 0.58
        metallic = 0.06
        clearcoat = 0.0
    else:
        slot = "dash"
        roughness = 0.62
        metallic = 0.05
        clearcoat = 0.0

    return CarMaterial(
        name=name,
        slot=slot,
        color=color,
        alpha=float(np.clip(alpha, 0.04, 1.0)),
        metallic=float(np.clip(metallic, 0.0, 1.0)),
        roughness=float(np.clip(roughness, 0.06, 0.96)),
        clearcoat=float(np.clip(clearcoat, 0.0, 1.0)),
        emission=0.0 if slot != "glass" else emission * 0.2,
        transparent=is_glass,
    )


@lru_cache(maxsize=4)
def load_porsche_boxster(
    driver_side: DriverSide = "left",
    glb_path: str | Path | None = None,
) -> tuple[CarSubMesh, ...]:
    """加载并对齐保时捷 Boxster 987.2 敞篷车模，返回按材质合批的静态子网格。"""
    path = Path(glb_path) if glb_path is not None else DEFAULT_CAR_GLB
    if not path.is_file():
        return ()

    data = path.read_bytes()
    if len(data) < 28 or data[:4] != b"glTF":
        raise ValueError(f"无效的 GLB 文件：{path}")
    json_len, json_type = struct.unpack_from("<II", data, 12)
    if json_type != 0x4E4F534A:
        raise ValueError(f"GLB 缺少 JSON 块：{path}")
    gltf = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    bin_header = 20 + json_len
    bin_len, bin_type = struct.unpack_from("<II", data, bin_header)
    if bin_type != 0x004E4942:
        raise ValueError(f"GLB 缺少 BIN 块：{path}")
    blob = data[bin_header + 8 : bin_header + 8 + bin_len]

    nodes = gltf.get("nodes") or []
    meshes = gltf.get("meshes") or []
    materials = [_parse_material(m) for m in (gltf.get("materials") or [])]
    default_mat = _parse_material(None)

    # 坐标系变换：右手 glTF (+X 车左) -> 左舵座舱 (+X 车右, 主驾在 x=0)。
    # 若 driver_side == "right"，则再沿 X 镜像为右舵。
    x_flip = 1.0 if driver_side == "right" else -1.0
    align = np.eye(4, dtype=np.float64)
    align[0, 0] = x_flip
    align[0, 3] = -BOXSTER_SHIFT[0] if driver_side == "right" else BOXSTER_SHIFT[0]
    align[1, 3] = BOXSTER_SHIFT[1]
    align[2, 3] = BOXSTER_SHIFT[2]
    flip_winding = (x_flip < 0.0)

    scene_idx = int(gltf.get("scene", 0))
    roots = (gltf.get("scenes") or [{}])[scene_idx].get("nodes") or []

    # 按材质属性合批，将重复未命名材质合并为 ~25 次静态 Draw Call。
    buckets: dict[CarMaterial, tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], int]] = {}

    def append_primitive(mat_idx: int, world_mat: np.ndarray, prim: dict[str, Any]) -> None:
        if prim.get("mode", 4) != 4:
            return
        attrs = prim.get("attributes") or {}
        if "POSITION" not in attrs:
            return
        pos_local = _read_accessor(gltf, blob, attrs["POSITION"]).astype(np.float64)
        if pos_local.size == 0:
            return

        if "indices" in prim:
            idx = _read_accessor(gltf, blob, prim["indices"]).astype(np.uint32).ravel()
        else:
            idx = np.arange(len(pos_local), dtype=np.uint32)
        if idx.size < 3:
            return
        idx = idx[: (idx.size // 3) * 3]

        m = align @ world_mat
        det = float(np.linalg.det(m[:3, :3]))
        verts = (pos_local @ m[:3, :3].T) + m[:3, 3]

        if "NORMAL" in attrs:
            n_local = _read_accessor(gltf, blob, attrs["NORMAL"]).astype(np.float64)
            inv_t = np.linalg.inv(m[:3, :3]).T
            norms = unit(n_local @ inv_t.T).astype(np.float32)
        else:
            norms = _compute_smooth_normals(verts, idx)

        tris = idx.reshape(-1, 3)
        if det < 0.0:
            tris = tris[:, ::-1]
        tris = tris.ravel()

        mat = materials[mat_idx] if 0 <= mat_idx < len(materials) else default_mat
        if mat not in buckets:
            buckets[mat] = ([], [], [], 0)
        v_list, n_list, t_list, v_off = buckets[mat]
        v_list.append(verts.astype(np.float32))
        n_list.append(norms)
        t_list.append((tris + np.uint32(v_off)).astype(np.uint32))
        buckets[mat] = (v_list, n_list, t_list, v_off + len(verts))

    def traverse(node_idx: int, parent_mat: np.ndarray) -> None:
        node = nodes[node_idx]
        world = parent_mat @ _node_matrix(node)
        if "mesh" in node:
            mesh_def = meshes[node["mesh"]]
            inst_ext = (node.get("extensions") or {}).get("EXT_mesh_gpu_instancing")
            if inst_ext and "attributes" in inst_ext:
                ia = inst_ext["attributes"]
                trans = _read_accessor(gltf, blob, ia["TRANSLATION"]).astype(np.float64) if "TRANSLATION" in ia else None
                rots = _read_accessor(gltf, blob, ia["ROTATION"]).astype(np.float64) if "ROTATION" in ia else None
                scales = _read_accessor(gltf, blob, ia["SCALE"]).astype(np.float64) if "SCALE" in ia else None
                n_inst = len(trans) if trans is not None else (len(rots) if rots is not None else len(scales))
                for k in range(n_inst):
                    im = np.eye(4, dtype=np.float64)
                    if scales is not None:
                        im = np.diag([scales[k, 0], scales[k, 1], scales[k, 2], 1.0]) @ im
                    if rots is not None:
                        im = _quat_to_mat4(rots[k]) @ im
                    if trans is not None:
                        tm = np.eye(4, dtype=np.float64)
                        tm[:3, 3] = trans[k]
                        im = tm @ im
                    inst_world = world @ im
                    for prim in mesh_def.get("primitives") or ():
                        append_primitive(int(prim.get("material", -1)), inst_world, prim)
            else:
                for prim in mesh_def.get("primitives") or ():
                    append_primitive(int(prim.get("material", -1)), world, prim)
        for ch in node.get("children") or ():
            traverse(ch, world)

    eye4 = np.eye(4, dtype=np.float64)
    for root_idx in roots:
        traverse(root_idx, eye4)

    result: list[CarSubMesh] = []
    # 不透明部件在前，透明玻璃在后。
    ordered = sorted(buckets.items(), key=lambda item: (item[0].transparent, item[0].name))
    for mat, (v_list, n_list, t_list, _) in ordered:
        verts = np.ascontiguousarray(np.vstack(v_list), dtype=np.float32)
        norms = np.ascontiguousarray(np.vstack(n_list), dtype=np.float32)
        tris = np.ascontiguousarray(np.concatenate(t_list), dtype=np.uint32)
        # 轻微垂直高度 AO：车底/脚坑柔和压暗，座舱上方通透明亮。
        ao = np.clip(0.76 + 0.24 * np.clip((verts[:, 1] + 0.58) / 0.85, 0.0, 1.0), 0.70, 1.0).astype(np.float32)
        result.append(CarSubMesh(material=mat, vertices=verts, normals=norms, ao=ao, triangles=tris))
    return tuple(result)
