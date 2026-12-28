"""Local receiver and scheduling tests. No camera, personal data or model weights required."""
from contextlib import ExitStack
from importlib.util import find_spec
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

if find_spec("aiohttp") and find_spec("PIL"):
    from aiohttp import WSMsgType, web
    from aiohttp.test_utils import TestClient, TestServer
    from interaction.mac_lan import Receiver, decode_frame, parallel_processor


@unittest.skipUnless(find_spec("aiohttp") and find_spec("PIL"), "Install optional LAN dependencies")
class CameraTest(unittest.IsolatedAsyncioTestCase):
    async def test_single_sender_and_latest_frame(self):
        receiver = Receiver("127.0.0.1", 8443)
        app = web.Application()
        app.router.add_get("/camera", receiver.camera)
        async with TestClient(TestServer(app)) as client:
            headers = {"Origin": receiver.origin}
            self.assertEqual((await client.get("/camera")).status, 403)
            async with client.ws_connect("/camera", headers=headers) as socket:
                await socket.send_str("wrong")
                self.assertEqual((await socket.receive()).type, WSMsgType.CLOSE)
            self.assertFalse(receiver.claimed)
            async with client.ws_connect("/camera", headers=headers) as socket:
                await socket.send_str(receiver.token)
                self.assertEqual((await socket.receive()).data, "ready")
                self.assertEqual((await client.get("/camera", headers=headers)).status, 403)
                receiver.voice_ready.set()
                for value in (0, 128, 255):
                    frame = np.full((480, 640, 3), value, dtype=np.uint8)
                    await socket.send_bytes(cv2.imencode(".jpg", frame)[1].tobytes())
                self.assertEqual((await socket.receive()).data, "voice_ready")
                await socket.close()
            self.assertTrue(receiver.finished.is_set())
            self.assertEqual((receiver.received, receiver.dropped), (3, 2))
            index, _, frame = receiver.frames.get_nowait()
            self.assertEqual(index, 3)
            self.assertEqual(frame[0, 0, 0], 255)

    def test_invalid_image(self):
        with self.assertRaises(ValueError):
            decode_frame(b"not jpeg")
        with self.assertRaises(ValueError):
            decode_frame(cv2.imencode(".jpg", np.zeros((32, 32, 3), np.uint8))[1].tobytes())

    def test_inference_order_and_cleanup(self):
        recognize = Mock(side_effect=lambda image: image)
        detect = Mock(side_effect=lambda image: image)
        backend = SimpleNamespace(infer=detect)
        tracker = SimpleNamespace(backend=backend, _last_inferred_frame=None, _last_inference=None,
                                  stride=2, cache_sec=.45)
        session = SimpleNamespace(recognize=recognize)

        def step(frame, frame_id, timestamp):
            self.assertIs(session.recognize(frame), frame)
            if frame_id in (1, 3, 4):
                self.assertIs(backend.infer(frame), frame)
                tracker._last_inferred_frame = frame_id
                tracker._last_inference = timestamp
            if frame_id == 4:
                raise RuntimeError("Controlled failure")

        pipeline = SimpleNamespace(behavior_tracker=tracker, process_frame=step)
        with ExitStack() as stack:
            process = parallel_processor(stack, pipeline, session)
            for index in range(1, 4):
                process(object(), index, index * .1)
            with self.assertRaises(RuntimeError):
                process(object(), 4, 1.0)
        self.assertEqual((recognize.call_count, detect.call_count), (4, 3))
        self.assertIs(session.recognize, recognize)
        self.assertIs(backend.infer, detect)
