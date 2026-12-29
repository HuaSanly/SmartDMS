"""3D 实体驾驶舱几何、6D/视线映射与 Qt OpenGL 渲染测试。"""

from __future__ import annotations

import unittest
from itertools import product
from unittest.mock import patch

import numpy as np

from perception.eye_tracker.inference import GazeZones
from ui.desktop.cockpit.behavior_poses import (
    GESTURE_HOLD_SEC, GESTURE_SPECS, GESTURE_TRANSITION_SEC,
    HAND_SIDE_CONFIRM_SEC, WHEEL_RIM_CLEARANCE, WHEEL_TUBE_RADIUS,
    bezier_wheel_transition, distance_to_wheel_torus, head_ellipsoid_norm,
    resolve_gesture_wrist,
)
from ui.desktop.cockpit.geometry import (
    DOME, DOME_RADIUS, EYES_BIND, FOREARM_LEN, HEAD_PIVOT, NECK_PIVOT,
    SHOULDER_L, SHOULDER_R, UPPER_ARM_LEN, WHEEL_GRIP_L, WHEEL_GRIP_R,
    build_geometry, panels, unit,
)
from ui.desktop.cockpit.mapper import (
    CockpitSmoother, compute_avatar_bones, head_pose, rotation, solve_arm_ik,
)
from ui.desktop.session import gaze_readout


def _make_state(
    *,
    yaw=0.0,
    pitch=0.0,
    roll=0.0,
    tvec=(0.0, 0.0, 560.0),
    gaze_yaw=0.0,
    gaze_pitch=0.0,
    gaze_target="road_ahead",
    gaze_valid=True,
    eyes_closed=False,
    ear=0.30,
    mar=0.18,
    driver_lock="locked",
    driver_id=1,
    behaviors=(),
    active_events=(),
    fatigue_level=0,
    fatigue_score=8.0,
    closure_sec=0.0,
):
    return {
        "head": {
            "detected": driver_lock == "locked",
            "euler_angles": {"yaw": yaw, "pitch": pitch, "roll": roll},
            "tvec": np.array(tvec, dtype=float).reshape(3, 1),
        },
        "eye_gaze": {
            "gaze_valid": gaze_valid,
            "gaze_target": gaze_target,
            "gaze_yaw_rel_deg": gaze_yaw,
            "gaze_pitch_rel_deg": gaze_pitch,
            "gaze_confidence": 0.92,
            "eyes_closed": eyes_closed,
            "ear_avg": ear,
            "mar": mar,
            "perclos": 0.05,
            "blink_rate": 16.0,
        },
        "behavior_observation": {
            "driver_lock": driver_lock,
            "driver_id": driver_id,
        },
        "behaviors": list(behaviors),
        "active_events": list(active_events),
        "fatigue": {
            "fatigue_level": fatigue_level,
            "fatigue_score": fatigue_score,
            "quality": {"data_valid": True, "is_warming_up": False},
            "metrics": {"current_eye_closure_sec": closure_sec},
        },
    }


class Cockpit3DTests(unittest.TestCase):
    def test_geometry_integrity_and_right_hand_mirror(self):
        left_meshes = build_geometry("left")
        right_meshes = build_geometry("right")
        self.assertEqual(len(left_meshes), len(right_meshes))
        self.assertGreaterEqual(len(left_meshes), 18)

        names = {m.name for m in left_meshes}
        for required in (
            "road_ahead", "instrument_cluster", "center_console", "rearview_mirror",
            "left_mirror", "right_mirror", "lap_phone_zone", "passenger_side",
            "wheel", "avatar", "arm_left", "arm_right", "hand_left", "hand_right",
            "pelvis", "leg_left", "leg_right", "shoe_left", "shoe_right", "hand_phone",
            "prop_cup", "prop_cup_cap", "prop_cigarette_filter", "prop_cigarette_body",
            "prop_cigarette_tip", "prop_food", "prop_food_filling",
            "dashboard", "tunnel", "eye_left", "eye_right", "mouth",
            "visor", "beam", "disc", "halo", "wall", "phone",
        ):
            self.assertIn(required, names)

        for mesh in left_meshes + right_meshes:
            self.assertEqual(mesh.vertices.ndim, 2)
            self.assertEqual(mesh.vertices.shape[1], 3)
            self.assertEqual(mesh.normals.shape, mesh.vertices.shape)
            self.assertTrue(np.isfinite(mesh.vertices).all())
            self.assertTrue(np.isfinite(mesh.normals).all())
            self.assertEqual(len(mesh.ao), len(mesh.vertices))
            self.assertTrue(np.all((mesh.ao >= 0.) & (mesh.ao <= 1.)))
            norms = np.linalg.norm(mesh.normals, axis=1)
            self.assertTrue(np.allclose(norms, 1.0, atol=1e-4))
            if mesh.triangles.size:
                self.assertLess(int(mesh.triangles.max()), len(mesh.vertices))
            if mesh.lines.size:
                self.assertLess(int(mesh.lines.max()), len(mesh.vertices))

        left_panels = panels("left")
        right_panels = panels("right")
        # 真实左舵默认不镜像：中控在右侧(+X)，左后视镜在左(-X)，右后视镜在右(+X)。
        self.assertGreater(left_panels["center_console"].center[0], 0)
        self.assertLess(right_panels["center_console"].center[0], 0)
        self.assertLess(left_panels["left_mirror"].center[0], 0)
        self.assertGreater(left_panels["right_mirror"].center[0], 0)
        self.assertLess(right_panels["left_mirror"].center[0], 0)
        self.assertGreater(right_panels["right_mirror"].center[0], 0)

    def test_avatar_closed_continuous_skin(self):
        meshes = {m.name: m for m in build_geometry()}
        self.assertFalse({"face", "torso", "neck"} & meshes.keys())
        avatar = meshes["avatar"]
        vertices, weights = avatar.vertices, avatar.weights
        np.testing.assert_allclose(weights.sum(axis=1), 1., atol=1e-7)
        self.assertTrue(np.all((weights >= 0) & (weights <= 1)))
        np.testing.assert_array_equal(weights[vertices[:,1] <= .145, 0], 1.)
        np.testing.assert_array_equal(weights[vertices[:,1] >= .265, 2], 1.)
        self.assertTrue(np.any((weights[:,1] > 0) & (weights[:,1] < 1)))
        self.assertTrue(np.all((avatar.ao >= .55) & (avatar.ao <= 1)))
        self.assertLess(avatar.ao.min(), .84)
        np.testing.assert_allclose(np.linalg.norm(avatar.normals, axis=1), 1., atol=1e-5)

        # 共享顶点、闭合流形、单个连通分量，排除独立封口的躯干或头部。
        faces = avatar.triangles.reshape(-1, 3)
        edges = np.column_stack((faces.ravel(), np.roll(faces, -1, axis=1).ravel()))
        pairs, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        self.assertTrue(np.all(counts == 2))
        self.assertEqual(len(vertices)-len(pairs)+len(faces), 2)
        adjacent = [[] for _ in vertices]
        for a, b in pairs:
            adjacent[a].append(b)
            adjacent[b].append(a)
        seen, pending = {0}, [0]
        while pending:
            for vertex in adjacent[pending.pop()]:
                if vertex not in seen:
                    seen.add(vertex)
                    pending.append(vertex)
        self.assertEqual(len(seen), len(vertices))
        a, b = pairs.T
        self.assertLess(np.max(np.linalg.norm(weights[a]-weights[b], axis=1)), .32)
        self.assertTrue((np.sum(avatar.normals[a]*avatar.normals[b], axis=1) > 0.).all())

    def test_joint_lock_and_gaze_origin(self):
        np.testing.assert_allclose(compute_avatar_bones([1.,0,0,0], [0.,0.,0.]),
                                   np.tile(np.eye(4), (3,1,1)), atol=1e-8)
        avatar = next(m for m in build_geometry() if m.name == "avatar")
        faces = avatar.triangles.reshape(-1, 3)
        neck_faces = faces[np.abs(avatar.vertices[faces[:,0],1]-.205) < .07]
        vertices = np.c_[avatar.vertices, np.ones(len(avatar.vertices))]
        a, b, c = vertices[neck_faces, :3].transpose(1, 0, 2)
        rest_normals = unit(np.cross(b-a, c-a))
        weights = avatar.weights[neck_faces]
        for signs in product((-1, 1), repeat=6):
            yaw, pitch, roll, dx, dy, dz = signs
            state = _make_state(yaw=45*yaw, pitch=35*pitch, roll=25*roll)
            _, q = head_pose(state["head"])
            bones = compute_avatar_bones(q, [.14*dx, .10*dy, .16*dz])
            for i, pivot in enumerate((NECK_PIVOT, HEAD_PIVOT)):
                point = np.r_[pivot, 1.]
                np.testing.assert_allclose(bones[i] @ point, bones[i+1] @ point, atol=1e-5)
            np.testing.assert_allclose(bones[2,:3,:3], rotation(q), atol=1e-6)
            # 关节锁定之外，验证 GPU 同样的线性混合在极限姿态下不会把颈部面片翻转。
            skin = (weights @ bones[:,:3].reshape(3,12)).reshape(-1,3,3,4)
            posed = np.einsum("nfij,nfj->nfi", skin, vertices[neck_faces])
            a, b, c = posed.transpose(1,0,2)
            expected = np.einsum("nij,nj->ni", skin[:,0,:,:3], rest_normals)
            self.assertTrue((np.sum(np.cross(b-a,c-a)*expected, axis=1) > 0.).all())
            neck_length = np.linalg.norm(bones[1,:3,:3] @ (HEAD_PIVOT-NECK_PIVOT))
            self.assertLessEqual(abs(neck_length-np.linalg.norm(HEAD_PIVOT-NECK_PIVOT)), .025001)

        smoother = CockpitSmoother()
        smoother.set_target(_make_state(yaw=45, pitch=35, roll=25))
        for _ in range(15):
            frame = smoother.step(1/60)
            np.testing.assert_allclose(frame.origin, frame.bones[2,:3] @ np.r_[EYES_BIND,1.], atol=1e-6)

    def test_head_pose_sign_conventions(self):
        _, q_right = head_pose({"euler_angles": {"yaw": 30.0, "pitch": 0.0, "roll": 0.0}})
        fwd_right = rotation(q_right) @ np.array([0.0, 0.0, 1.0])
        self.assertGreater(fwd_right[0], 0.45)
        self.assertGreater(fwd_right[2], 0.8)

        _, q_down = head_pose({"euler_angles": {"yaw": 0.0, "pitch": 25.0, "roll": 0.0}})
        fwd_down = rotation(q_down) @ np.array([0.0, 0.0, 1.0])
        self.assertLess(fwd_down[1], -0.40)
        self.assertGreater(fwd_down[2], 0.8)

    def test_neutral_anchor_soft_clamp_and_reset(self):
        smoother = CockpitSmoother("left")
        for _ in range(15):
            smoother.set_target(_make_state(tvec=(20.0, -10.0, 560.0)))
        self.assertIsNotNone(smoother.tvec_ref)
        self.assertTrue(np.allclose(smoother.tvec_ref, [20.0, -10.0, 560.0]))

        target = smoother.set_target(_make_state(tvec=(920.0, -610.0, 60.0)))
        self.assertLess(abs(target.offset[0]), 0.141)
        self.assertLess(abs(target.offset[1]), 0.101)
        self.assertLess(abs(target.offset[2]), 0.161)
        self.assertGreater(target.offset[2], 0.12)

        smoother.reset_neutral_pose()
        self.assertIsNone(smoother.tvec_ref)
        self.assertTrue(np.allclose(smoother.target.offset, 0.0))

    def test_mirrored_pose_and_all_panel_hits(self):
        for side, mirrored in (("left", True), ("left", False), ("right", True)):
            smoother = CockpitSmoother(side, visual_mirror=mirrored)
            sign = -1 if side == "left" and mirrored else 1
            smoother.set_target(_make_state())
            target = smoother.set_target(_make_state(yaw=30, roll=18, tvec=(85,0,560)))
            self.assertGreater(sign*rotation(target.quaternion)[0,2], 0.)
            self.assertGreater(sign*rotation(target.quaternion)[1,0], 0.)
            self.assertLess(sign*target.offset[0], 0.)
            for zone, panel in panels(side, mirrored).items():
                with self.subTest(side=side, mirrored=mirrored, zone=zone):
                    expected = panel.point(.18, -.24)
                    ray = unit(expected-EYES_BIND)
                    yaw = sign*np.degrees(np.arctan2(ray[0],ray[2]))
                    pitch = -np.degrees(np.arcsin(ray[1]))
                    raw = _make_state(gaze_yaw=yaw, gaze_pitch=pitch, gaze_target=zone)
                    smoother.set_target(raw)
                    frame = smoother.step(4.)
                    self.assertEqual(frame.zone, zone)
                    np.testing.assert_allclose(frame.direction, ray, atol=1e-6)
                    np.testing.assert_allclose(frame.hit_point, expected, atol=1e-5)
                    np.testing.assert_allclose(frame.hit_normal, panel.facing(.18), atol=1e-5)
            smoother.set_target(_make_state(gaze_yaw=-65, gaze_target="off_road_other"))
            frame = smoother.step(4.)
            self.assertAlmostEqual(np.linalg.norm(frame.hit_point-DOME), DOME_RADIUS)
            self.assertGreater(-sign*frame.hit_point[0], 0)

    def test_lhd_left_oblique_camera_and_porsche_glb(self):
        from ui.desktop.cockpit.gltf_loader import load_porsche_boxster
        from ui.desktop.cockpit.renderer import OrbitCamera

        # 验证真实左舵保时捷 Boxster 987.2 车模成功加载、几何合法且具备语义材质槽位。
        subs = load_porsche_boxster("left")
        self.assertGreater(len(subs), 5)
        slots = {sub.material.slot for sub in subs}
        self.assertTrue({"paint", "leather", "glass"} <= slots)
        for sub in subs:
            self.assertTrue(np.isfinite(sub.vertices).all())
            self.assertTrue(np.isfinite(sub.normals).all())
            self.assertEqual(len(sub.ao), len(sub.vertices))
            self.assertLess(int(sub.triangles.max()), len(sub.vertices))

        # 默认左斜机位（方案 A）：相机位于主驾左后外侧上方，画面自左向右展开真实左舵座舱。
        camera = OrbitCamera()
        self.assertEqual(camera.preset_name, "left_oblique")
        vp, eye = camera.view_projection(640, 480)
        self.assertLess(eye[0], 0.)
        self.assertGreater(eye[1], EYES_BIND[1])
        self.assertLess(eye[2], EYES_BIND[2])

        def screen_x(point):
            clip = vp @ np.r_[point, 1.]
            return clip[0] / clip[3]

        driver_x = screen_x(EYES_BIND)
        self.assertLess(driver_x, screen_x(panels()["passenger_side"].center))
        self.assertLess(driver_x, screen_x(panels()["right_mirror"].center))
        self.assertLess(screen_x(panels()["left_mirror"].center), driver_x)

        # 真实左舵物理方向：向左看左镜(-X)，向右看右镜/中控(+X)。
        for zone, yaw, pitch, sign in (
            ("left_mirror", -32, 0, -1), ("right_mirror", 32, 0, 1),
            ("center_console", 26, 17, 1), ("road_ahead", 0, 0, 0),
        ):
            smoother = CockpitSmoother("left")
            raw = _make_state(yaw=yaw, gaze_yaw=yaw, gaze_pitch=pitch, gaze_target=zone)
            readout = gaze_readout(raw)
            smoother.set_target(raw, readout)
            state = smoother.step(3.)
            self.assertEqual(state.zone, zone)
            if sign:
                self.assertEqual(np.sign(state.hit_point[0]), sign)
            else:
                self.assertAlmostEqual(state.hit_point[0], 0., places=6)
            self.assertEqual(np.sign(rotation(state.quaternion)[0, 2]), sign)
            self.assertEqual(np.sign(state.direction[0]), sign)
            self.assertEqual(state.ghost, 0.)

    def test_two_bone_arm_ik_and_behavior_gestures(self):
        meshes = {m.name: m for m in build_geometry("left")}
        for arm_name in ("arm_left", "arm_right"):
            arm = meshes[arm_name]
            np.testing.assert_allclose(arm.weights.sum(axis=1), 1.0, atol=1e-6)
            self.assertTrue(np.all((arm.weights >= 0.0) & (arm.weights <= 1.0)))

        # 验证肩->肘->腕精确闭合（零脱节）与手臂长度恒定。
        torso_rot = np.eye(3)
        for side, sh, grip in ((-1.0, SHOULDER_L, WHEEL_GRIP_L), (1.0, SHOULDER_R, WHEEL_GRIP_R)):
            bones, hand_mat, elbow = solve_arm_ik(sh, grip, torso_rot, side)
            np.testing.assert_allclose(bones[0] @ [0, 0, 0, 1], np.r_[sh, 1], atol=1e-5)
            np.testing.assert_allclose(bones[1] @ [0, 0, 0, 1], np.r_[sh, 1], atol=1e-5)
            np.testing.assert_allclose(bones[1] @ [0, 0, UPPER_ARM_LEN, 1], np.r_[elbow, 1], atol=1e-5)
            np.testing.assert_allclose(bones[2] @ [0, 0, UPPER_ARM_LEN, 1], np.r_[elbow, 1], atol=1e-5)
            wrist = bones[2] @ [0, 0, UPPER_ARM_LEN + FOREARM_LEN, 1]
            np.testing.assert_allclose(wrist, hand_mat @ [0, 0, 0, 1], atol=1e-5)
            self.assertAlmostEqual(float(np.linalg.norm(elbow - sh)), UPPER_ARM_LEN, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(wrist[:3] - elbow)), FOREARM_LEN, places=5)

        # 验证接打电话与使用手机手势平滑抬起、结束后平滑回方向盘 3 点位。
        smoother = CockpitSmoother("left")
        call_state = _make_state(behaviors=[{"label": "phone_call", "duration_sec": 1.0}])
        smoother.set_target(call_state, gaze_readout(call_state))
        for _ in range(50):
            cur = smoother.step(1 / 60)
        self.assertEqual(cur.hand_prop, "phone_call")
        self.assertGreater(cur.wrist_right[1], 0.25)

        normal = _make_state()
        smoother.set_target(normal, gaze_readout(normal))
        for _ in range(60):
            cur = smoother.step(1 / 60)
        self.assertIsNone(cur.hand_prop)
        self.assertIsNone(cur.active_behavior)
        np.testing.assert_allclose(cur.wrist_right, WHEEL_GRIP_R, atol=0.01)

    def test_fixed_behavior_gestures_preserve_live_head_and_avoid_clipping(self):
        # 覆盖全部 7 种固定手势行为：验证头部保持实时连续跟随，且手腕在极端头姿与过渡弧线中均零穿模。
        expected_props = {
            "phone_call": "phone_call",
            "phone_use": "phone_use",
            "drinking": "cup",
            "smoking": "cigarette",
            "eating": "food",
            "yawning": None,
            "eye_rubbing": None,
        }
        self.assertEqual(set(GESTURE_SPECS), set(expected_props))

        extreme_poses = (
            (0.0, 0.0, 0.0, (0.0, 0.0, 560.0)),
            (-42.0, 22.0, -18.0, (90.0, -40.0, 440.0)),
            (40.0, -28.0, 16.0, (-80.0, 35.0, 660.0)),
            (-25.0, 30.0, 12.0, (60.0, -30.0, 420.0)),
        )
        for label, expected_prop in expected_props.items():
            spec = GESTURE_SPECS[label]
            for hand_side in ("right", "left"):
                for yaw, pitch, roll, tvec in extreme_poses:
                    with self.subTest(behavior=label, hand=hand_side, yaw=yaw, pitch=pitch, roll=roll):
                        smoother = CockpitSmoother("left")
                        # 先建立中性参考点，再施加目标头姿与行为。
                        smoother.set_target(_make_state(tvec=(0.0, 0.0, 560.0)))
                        raw = _make_state(
                            yaw=yaw, pitch=pitch, roll=roll, tvec=tvec,
                            behaviors=[{"label": label, "duration_sec": 1.2, "hand_side": hand_side}],
                        )
                        _, q_expected = head_pose(raw["head"])
                        smoother.set_target(raw, gaze_readout(raw))
                        for _ in range(45):
                            cur = smoother.step(1 / 60)

                        # 1. 头部保持实时连续映射（不被行为强行锁死）。
                        np.testing.assert_allclose(cur.bones[2, :3, :3], rotation(q_expected), atol=1e-2)
                        self.assertEqual(cur.active_behavior, label)
                        self.assertEqual(cur.active_hand, hand_side)
                        self.assertEqual(cur.hand_prop, expected_prop)

                        # 2. 动作手远离头部椭球与方向盘圆环，未参与动作的另一只手稳扶方向盘。
                        active_wrist = cur.wrist_left if hand_side == "left" else cur.wrist_right
                        idle_wrist = cur.wrist_right if hand_side == "left" else cur.wrist_left
                        idle_grip = WHEEL_GRIP_R if hand_side == "left" else WHEEL_GRIP_L
                        np.testing.assert_allclose(idle_wrist, idle_grip, atol=1e-3)
                        self.assertGreaterEqual(head_ellipsoid_norm(active_wrist, cur.bones[2]), 0.995)
                        self.assertGreaterEqual(
                            distance_to_wheel_torus(active_wrist), WHEEL_RIM_CLEARANCE - 2e-3,
                        )
                        if label == "yawning":
                            self.assertGreaterEqual(cur.mouth_open, 0.85)

                        # 3. 绕盘过渡弧线中段同样不穿透方向盘握圈管体。
                        sh_bind = SHOULDER_L if hand_side == "left" else SHOULDER_R
                        sh = cur.bones[0, :3, :3] @ sh_bind + cur.bones[0, :3, 3]
                        target_w = resolve_gesture_wrist(
                            spec, cur.quaternion, cur.offset, cur.bones[0], cur.bones[2],
                            sh, cur.time_sec, hand=hand_side,
                        )
                        for blend in (0.35, 0.55, 0.75, 0.95):
                            mid = bezier_wheel_transition(
                                target_w, blend, spec.via_offset_for(hand_side),
                                sh, cur.bones[0], cur.bones[2], hand=hand_side,
                            )
                            self.assertGreater(distance_to_wheel_torus(mid), WHEEL_TUBE_RADIUS + 0.008)
                            self.assertGreaterEqual(head_ellipsoid_norm(mid, cur.bones[2]), 0.995)

    def test_left_right_hand_inference_switching_and_rules_side(self):
        # 1. 无显式 hand_side 时，按物体 bbox 相对人脸框水平位置自动推断左右手，且合并 active_events 不丢失手别。
        smoother = CockpitSmoother("left")
        left_phone_state = _make_state(
            behaviors=[{"label": "phone_use", "duration_sec": 1.0, "bbox": (420, 260, 480, 360)}],
            active_events=[{"type": "phone_use", "level": 2}],
        )
        left_phone_state["head"]["face_bbox"] = (240, 120, 360, 240)
        smoother.set_target(left_phone_state, gaze_readout(left_phone_state))
        for _ in range(30):
            cur = smoother.step(1 / 60)
        self.assertEqual(cur.active_behavior, "phone_use")
        self.assertEqual(cur.active_hand, "left")
        self.assertEqual(cur.hand_prop, "phone_use")
        self.assertLess(cur.wrist_left[0], -0.15)
        np.testing.assert_allclose(cur.wrist_right, WHEEL_GRIP_R, atol=1e-3)

        # 2. 单帧短暂误判右手不应闪烁瞬移，持续确认后左手回盘、右手抬起接管手机。
        right_phone_state = _make_state(
            behaviors=[{"label": "phone_use", "duration_sec": 1.5, "hand_side": "right"}],
        )
        smoother.set_target(right_phone_state, gaze_readout(right_phone_state))
        cur = smoother.step(1 / 60)
        self.assertEqual(cur.active_hand, "left")

        switch_steps = int((HAND_SIDE_CONFIRM_SEC + GESTURE_TRANSITION_SEC + 0.15) * 60)
        for _ in range(switch_steps):
            cur = smoother.step(1 / 60)
        self.assertEqual(cur.active_hand, "right")
        self.assertEqual(cur.hand_prop, "phone_use")
        self.assertGreater(cur.wrist_right[0], 0.15)
        np.testing.assert_allclose(cur.wrist_left, WHEEL_GRIP_L, atol=1e-3)

        # 3. 验证上游 behavior_tracker Rules 对左手(9)与右手(10)均正确输出 hand_side。
        from perception.behavior_tracker.inference.rules import Rules
        from perception.behavior_tracker.inference.types import Detection, Person

        for wrist_idx, expected_side in ((9, "left"), (10, "right")):
            kpts = np.zeros((17, 3), dtype=float)
            kpts[0] = (300, 160, 0.95)   # nose
            kpts[1] = (320, 145, 0.95)   # left eye
            kpts[2] = (280, 145, 0.95)   # right eye
            kpts[3] = (345, 160, 0.95)   # left ear
            kpts[4] = (255, 160, 0.95)   # right ear
            kpts[5] = (370, 260, 0.95)   # left shoulder
            kpts[6] = (230, 260, 0.95)   # right shoulder
            kpts[7] = (390, 350, 0.95)   # left elbow
            kpts[8] = (210, 350, 0.95)   # right elbow
            kpts[9] = (365, 340, 0.95)   # left wrist
            kpts[10] = (235, 340, 0.95)  # right wrist
            wx, wy = kpts[wrist_idx, :2]
            phone_box = (wx - 22, wy - 35, wx + 22, wy + 35)
            person = Person((180, 90, 420, 450), 0.95, kpts)
            rules = Rules(0.3, "full", phone_use_front=True)
            ev, _ = rules.analyze(
                1, {1: person}, [Detection("phone", 0.9, phone_box)],
                frozenset(("phone",)), 1.0, None,
            )
            self.assertIn("phone_use", ev)
            self.assertEqual(ev["phone_use"].hand_side, expected_side)

    def test_behavior_gesture_priority_hold_and_direct_switch(self):
        smoother = CockpitSmoother("left")
        # 并发行为优先级：phone_call > drinking > yawning。
        multi = _make_state(behaviors=[
            {"label": "yawning", "duration_sec": 1.0},
            {"label": "drinking", "duration_sec": 1.0},
            {"label": "phone_call", "duration_sec": 1.0},
        ])
        smoother.set_target(multi, gaze_readout(multi))
        for _ in range(30):
            cur = smoother.step(1 / 60)
        self.assertEqual(cur.active_behavior, "phone_call")
        self.assertEqual(cur.hand_prop, "phone_call")

        # 短时丢帧（小于保持窗口）不应闪烁撤回方向盘。
        empty = _make_state()
        smoother.set_target(empty, gaze_readout(empty))
        hold_steps = max(1, int((GESTURE_HOLD_SEC * 0.5) * 60))
        for _ in range(hold_steps):
            cur = smoother.step(1 / 60)
        self.assertEqual(cur.active_behavior, "phone_call")
        self.assertEqual(cur.hand_prop, "phone_call")

        # 直接从 phone_call 切换到 drinking：不经过方向盘，平滑切换至水杯道具。
        drink = _make_state(behaviors=[{"label": "drinking", "duration_sec": 1.0}])
        smoother.set_target(drink, gaze_readout(drink))
        for _ in range(25):
            cur = smoother.step(1 / 60)
        self.assertEqual(cur.active_behavior, "drinking")
        self.assertEqual(cur.hand_prop, "cup")

        # 行为完全结束后，经保持期 + 过渡期平滑回正方向盘 3 点位。
        smoother.set_target(empty, gaze_readout(empty))
        exit_steps = int((GESTURE_HOLD_SEC + GESTURE_TRANSITION_SEC + 0.15) * 60)
        for _ in range(exit_steps):
            cur = smoother.step(1 / 60)
        self.assertIsNone(cur.active_behavior)
        self.assertIsNone(cur.hand_prop)
        np.testing.assert_allclose(cur.wrist_right, WHEEL_GRIP_R, atol=1e-3)

    def test_eyes_mouth_and_search_state(self):
        smoother = CockpitSmoother()
        smoother.set_target(_make_state(eyes_closed=True, closure_sec=.75, mar=.85))
        frame = smoother.step(2.)
        self.assertLess(frame.eye_open, .01)
        self.assertGreater(frame.eye_alert, .99)
        self.assertGreater(frame.mouth_open, .9)
        smoother.set_target(_make_state(ear=.31, mar=.1))
        frame = smoother.step(2.)
        self.assertGreater(frame.eye_open, .99)
        self.assertLess(frame.eye_alert, .01)
        self.assertLess(frame.mouth_open, .11)

    def test_smoother_convergence_ghost_and_spatial_alerts(self):
        smoother = CockpitSmoother("left")
        state = _make_state(
            yaw=24.0,
            pitch=14.0,
            gaze_yaw=28.0,
            gaze_pitch=16.0,
            gaze_target="center_console",
            behaviors=[{"label": "phone_use", "duration_sec": 1.2}],
            active_events=[{"type": "driver_interference", "level": 2}],
        )
        smoother.set_target(state, gaze_readout(state))
        for _ in range(40):
            cur = smoother.step(1 / 60)
        self.assertGreater(cur.gaze_alpha, 0.95)
        self.assertLess(cur.ghost, 0.05)
        cues = {a.cue for a in cur.spatial_alerts}
        self.assertTrue({"phone", "wall"} <= cues)
        self.assertEqual(cur.spatial_alerts[0].tone, "danger")

        lost = _make_state(driver_lock="searching", gaze_valid=False)
        smoother.set_target(lost, gaze_readout(lost))
        for _ in range(45):
            cur = smoother.step(1 / 60)
        self.assertLess(cur.gaze_alpha, 0.05)
        self.assertGreater(cur.ghost, 0.95)

    def test_gaze_trail_and_dwell_tracking(self):
        smoother = CockpitSmoother("left")
        for step_idx in range(24):
            yaw = 10.0 + step_idx * 1.1
            st = _make_state(gaze_yaw=yaw, gaze_pitch=14.0, gaze_target="center_console")
            smoother.set_target(st, gaze_readout(st))
            cur = smoother.step(0.05)
        self.assertGreater(cur.zone_dwell_sec, 0.9)
        self.assertGreaterEqual(len(cur.gaze_trail), 3)
        # 1.6 秒无有效视线后，余晖轨迹应自动自然消退。
        lost = _make_state(driver_lock="searching", gaze_valid=False)
        smoother.set_target(lost, gaze_readout(lost))
        for _ in range(34):
            cur = smoother.step(0.05)
        self.assertEqual(len(cur.gaze_trail), 0)
        self.assertEqual(cur.zone_dwell_sec, 0.0)

    def test_outside_mirror_warning_tone(self):
        zones = GazeZones()
        state = _make_state(gaze_yaw=52.0, gaze_pitch=0.0, gaze_target="off_road_other")
        readout = gaze_readout(state, zones=zones)
        self.assertTrue(readout.outside_mirror)
        self.assertTrue(readout.warning)
        smoother = CockpitSmoother("left")
        target = smoother.set_target(state, readout)
        self.assertTrue(target.outside_mirror)
        self.assertEqual(target.tone, "warning")

    def test_qt_cockpit_and_dashboard_opengl_smoke(self):
        from PyQt6.QtGui import QImage, QSurface, QSurfaceFormat
        from PyQt6.QtWidgets import QApplication, QWidget
        from ui.desktop.window import MonitorWindow
        from ui.desktop.cockpit import Cockpit3DCard
        from ui.desktop.dashboard import Dashboard, FatigueEyeCard
        from ui.desktop.voice_card import VoiceCard

        app = QApplication.instance() or QApplication([])

        card = Cockpit3DCard()
        card.resize(560, 420)
        card.show()
        app.processEvents()

        state = _make_state(
            yaw=18.0,
            pitch=10.0,
            tvec=(12.0, -5.0, 520.0),
            gaze_yaw=24.0,
            gaze_pitch=14.0,
            gaze_target="center_console",
            behaviors=[{"label": "phone_use", "duration_sec": 1.5}],
        )
        payload = {
            "state": state,
            "gaze": gaze_readout(state),
            "gaze_zones": GazeZones(),
            "events": (),
        }
        card.refresh(payload)
        for _ in range(10):
            card.viewport.smoother.step(1 / 60)
        card.viewport.update()
        app.processEvents()

        self.assertTrue(card.viewport.gl_ready)
        img = card.viewport.grabFramebuffer()
        self.assertFalse(img.isNull())
        self.assertGreater(img.width(), 0)
        self.assertGreater(img.height(), 0)
        viewport = card.viewport
        self.assertIsInstance(viewport, QWidget)
        self.assertEqual(viewport.camera.preset_name, "left_oblique")
        self.assertFalse(viewport.dark_mode)
        self.assertEqual(card.zone_pill.text(), "已锁定驾驶员")
        card.refresh({"state": {"head": {"detected": False}}, "gaze": gaze_readout({"head": {"detected": False}})})
        self.assertEqual(card.zone_pill.text(), "正在寻找驾驶员")
        card.refresh(payload)
        self.assertEqual(card.zone_pill.text(), "已锁定驾驶员")
        for name in ("front_face", "top", "left_oblique"):
            viewport.set_preset(name, animate=False)
            self.assertEqual(card.preset_segment.currentRouteKey(), name)
            self.assertFalse(viewport.grabFramebuffer().isNull())
        # 验证新增道具与打哈欠手势离屏渲染无 OpenGL 错误。
        for behavior_label in ("drinking", "smoking", "eating", "yawning"):
            b_state = _make_state(yaw=10.0, pitch=4.0, behaviors=[{"label": behavior_label, "duration_sec": 1.2}])
            viewport.push_state(b_state, gaze_readout(b_state), driver_side="left")
            for _ in range(30):
                viewport.smoother.step(1 / 60)
            self.assertFalse(viewport.grabFramebuffer().isNull())
        card.refresh(payload)
        for _ in range(30):
            viewport.smoother.step(1 / 60)
        viewport.set_preset("left_oblique", animate=False)
        self.assertTrue(viewport._ctx.makeCurrent(viewport._surface))
        try:
            fmt = viewport._ctx.format()
            self.assertGreaterEqual(fmt.version(), (4, 1))
            self.assertEqual(fmt.profile(), QSurfaceFormat.OpenGLContextProfile.CoreProfile)
            self.assertTrue(viewport._fbo_static.isValid())
            self.assertTrue(viewport._fbo_scene.isValid())
            self.assertIsNotNone(viewport._fbo_shadow)
            self.assertTrue(viewport._fbo_shadow.isValid())
            self.assertEqual(viewport._gl.glGetError(), 0)
            for prog in viewport._programs.values():
                self.assertTrue(prog.isLinked())
                self.assertEqual(prog.log().strip(), "")
        finally:
            viewport._ctx.doneCurrent()
        # 相同机位仅更新人偶，换机位时重建静态颜色和深度。
        with patch.object(viewport, "_draw_scene_gl", wraps=viewport._draw_scene_gl) as draw:
            viewport.smoother.set_target(_make_state(yaw=-26.0))
            viewport.smoother.step(.1)
            self.assertFalse(viewport.grabFramebuffer().isNull())
            self.assertEqual([call.kwargs["static"] for call in draw.call_args_list], [False])
            draw.reset_mock()
            viewport.set_preset("front_face", animate=False)
            self.assertFalse(viewport.grabFramebuffer().isNull())
            self.assertEqual([call.kwargs["static"] for call in draw.call_args_list], [True, False])
        viewport.set_preset("left_oblique", animate=False)
        rgba = img.convertToFormat(QImage.Format.Format_RGBA8888)
        pixels = np.frombuffer(rgba.constBits().asstring(rgba.sizeInBytes()), np.uint8).reshape(-1, 4)
        self.assertTrue((pixels[:, 3] == 255).all())
        # 默认浅色影棚模式：背景明亮通透（平均亮度 > 140），同时存在高对比度深色人偶剪影。
        luma = pixels[:, :3].mean(axis=1)
        self.assertGreater(float(luma.mean()), 140.0)
        self.assertGreater(np.count_nonzero(luma < 115.0), len(pixels) * 0.01)

        # 全屏自动切换深色剧场模式。
        card.set_expanded(True)
        self.assertTrue(viewport.dark_mode)
        dark_img = viewport.grabFramebuffer()
        dark_rgba = dark_img.convertToFormat(QImage.Format.Format_RGBA8888)
        dark_pixels = np.frombuffer(dark_rgba.constBits().asstring(dark_rgba.sizeInBytes()), np.uint8).reshape(-1, 4)
        self.assertLess(float(dark_pixels[:, :3].mean()), 110.0)
        card.set_expanded(False)
        self.assertFalse(viewport.dark_mode)

        window = MonitorWindow({})
        window.show()
        app.processEvents()
        try:
            self.assertTrue(window.dashboard.cards["cockpit"].viewport.gl_ready)
            self.assertEqual(window.windowHandle().surfaceType(), QSurface.SurfaceType.RasterSurface)
        finally:
            window.close()

        fe = FatigueEyeCard(None)
        fe.refresh(payload)
        self.assertEqual(fe.score.text(), "8")
        self.assertEqual(fe.values["perclos"].text(), "5%")

        voice = VoiceCard(None)
        dash = Dashboard({}, voice, None)
        dash.resize(1400, 820)
        dash.show()
        dash.refresh(payload, "")
        dash.set_cockpit_expanded(True)
        dash.refresh(payload, "")
        app.processEvents()
        self.assertEqual(dash.cards["cockpit"].width(), dash.width())
        self.assertGreater(dash.cards["cockpit"].viewport.width(), dash.width() - 60)
        dash.set_cockpit_expanded(False)
        dash.refresh(payload, "")
        app.processEvents()
        self.assertLess(dash.cards["cockpit"].width(), dash.width() * 0.5)

        card.suspend()
        dash.cards["cockpit"].suspend()
        card.close()
        dash.close()
        fe.close()


if __name__ == "__main__":
    unittest.main()
