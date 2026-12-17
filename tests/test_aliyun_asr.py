import asyncio
import json
import tempfile
import threading
import unittest
import wave

import websockets

from aliyun_asr import transcribe_wav_aliyun


class AliyunASRProtocolTest(unittest.TestCase):
    def test_dashscope_websocket_protocol_streams_pcm_and_returns_timed_sentences(self):
        received = {"run_task": None, "pcm_bytes": 0, "finished": False, "auth": None}

        async def handler(ws):
            received["auth"] = ws.request.headers.get("Authorization")
            async for msg in ws:
                if isinstance(msg, bytes):
                    received["pcm_bytes"] += len(msg)
                    continue
                data = json.loads(msg)
                action = data.get("header", {}).get("action")
                task_id = data.get("header", {}).get("task_id")
                if action == "run-task":
                    received["run_task"] = data
                    await ws.send(json.dumps({"header": {"event": "task-started", "task_id": task_id}, "payload": {}}))
                elif action == "finish-task":
                    received["finished"] = True
                    # Send partial (must be ignored) + two final sentences
                    await ws.send(json.dumps({
                        "header": {"event": "result-generated", "task_id": task_id},
                        "payload": {"output": {"sentence": {"sentence_id": 1, "begin_time": 100, "end_time": 900, "text": "部分", "sentence_end": False}}},
                    }))
                    await ws.send(json.dumps({
                        "header": {"event": "result-generated", "task_id": task_id},
                        "payload": {"output": {"sentence": {"sentence_id": 1, "begin_time": 100, "end_time": 1400, "text": "大家好，今天开会讨论架构。", "sentence_end": True}}},
                    }))
                    await ws.send(json.dumps({
                        "header": {"event": "result-generated", "task_id": task_id},
                        "payload": {"output": {"sentence": {"sentence_id": 2, "begin_time": 1600, "end_time": 2900, "text": "我们直接上最优方案。", "sentence_end": True}}},
                    }))
                    await ws.send(json.dumps({"header": {"event": "task-finished", "task_id": task_id}, "payload": {}}))
                    break

        port_holder = {}
        ready = threading.Event()
        stop_event_holder = {}

        def run_server():
            async def main():
                stop = asyncio.Event()
                stop_event_holder["loop"] = asyncio.get_running_loop()
                stop_event_holder["stop"] = stop
                async with websockets.serve(handler, "127.0.0.1", 0) as srv:
                    port_holder["port"] = srv.sockets[0].getsockname()[1]
                    ready.set()
                    await stop.wait()
            asyncio.run(main())

        t = threading.Thread(target=run_server, daemon=True)
        t.start()
        ready.wait(timeout=5)
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                with wave.open(f.name, "wb") as w:
                    w.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    w.writeframes(b"\x00\x01" * 16000)  # 1s PCM = 32000 bytes
                segs = transcribe_wav_aliyun(
                    f.name,
                    3000,
                    api_key="sk-test-dashscope",
                    model="paraformer-realtime-v2",
                    ws_url=f"ws://127.0.0.1:{port_holder['port']}",
                )
        finally:
            stop_event_holder["loop"].call_soon_threadsafe(stop_event_holder["stop"].set)
            t.join(timeout=3)

        self.assertEqual(received["auth"], "bearer sk-test-dashscope")
        self.assertEqual(received["pcm_bytes"], 32000)
        self.assertTrue(received["finished"])
        self.assertEqual(received["run_task"]["payload"]["model"], "paraformer-realtime-v2")
        self.assertEqual(len(segs), 2)
        self.assertEqual(segs[0]["text"], "大家好，今天开会讨论架构。")
        self.assertEqual((segs[0]["start_ms"], segs[0]["end_ms"]), (100, 1400))
        self.assertEqual(segs[1]["text"], "我们直接上最优方案。")


if __name__ == "__main__":
    unittest.main()
