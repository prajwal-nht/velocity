import time

import socketio
import uvicorn
import asyncio
import yaml
import os


class SocketServer:
    def __init__(self, pipeline, config_path="socket_server/socket_config.yaml"):
        """
        :param pipeline: An instance of your Pipeline (or a proxy to it)
        """
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"Socket config not found: {config_path}")
        with open(config_path, "r") as f:
            self.cfg = yaml.safe_load(f)

        self.pipeline = pipeline
        self.logger = pipeline.logger
        self.host = self.cfg.get("host", "0.0.0.0")
        self.port = self.cfg.get("port", 1886)

        self.sio = socketio.AsyncServer(async_mode='asgi', cors_allowed_origins='*')
        self.app = socketio.ASGIApp(self.sio)

        @self.sio.event
        async def connect(sid, environ):
            self.logger.info(f"[SocketServer] Client connected: {sid}, \nenviron={environ}")
            await self.pipeline_connect(sid, environ)

        @self.sio.event
        async def disconnect(sid):
            self.logger.info(f"[SocketServer] Client disconnected: {sid}")

        @self.sio.event
        async def start(sid, data):
            self.logger.info(f"[SocketServer] Start received from {sid}: {data}")
            await self.pipeline_start(sid, data)

        @self.sio.event
        async def stop(sid, data):
            self.logger.info(f"[SocketServer] Stop received from {sid}")
            await self.pipeline_stop(sid, data)

    async def pipeline_connect(self, sid, environ):
        await self.sio.emit('initial_connection_ack', {'status': 'connect'}, to=sid)

    async def pipeline_start(self, sid, data):
        exercise_name = data.get("exercise_name", "no_exercise") # should be in always on, if no should we crash?
        member_id = data.get("memberId", "no_register_member") #UUID
        user_height = data.get("user_height", 0) # in cm!
        # If pipeline has an async method start(), call it
        await self.pipeline.start_pipeline(exercise_name, member_id, user_height)
        await self.sio.emit('start_ack', {'status': 'started'}, to=sid)

    async def pipeline_stop(self, sid, data):
        await self.pipeline.stop_pipeline()
        await self.sio.emit('stop_ack', {'status': 'stopped'}, to=sid)

    async def send_message(self, event_name, payload, room=None, timeout: float = 5.0):
        """ Pipeline calls this to emit data. """
        self.logger.info(f"[SocketServer] Emitting '{event_name}' => {payload}")
        try:
            send_start_ms = time.perf_counter() * 1000.0
            await self.sio.call(event_name, payload, to=room, timeout=timeout)
            ack_arrival_ms = time.perf_counter() * 1000.0
            # Compute the round‑trip time entirely on the server
            rtt_ms = ack_arrival_ms - send_start_ms
            self.logger.info(
                f"[SocketServer] '{event_name}' round‑trip time={rtt_ms:.2f} ms"
            )
        except asyncio.TimeoutError:
            self.logger.warning(f"[SocketServer] Ack timeout for event '{event_name}' after {timeout}s")

    def run(self):
        uvicorn.run(self.app, host=self.host, port=self.port)
