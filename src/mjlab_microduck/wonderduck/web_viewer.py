"""Serve the Wonderduck deployment simulator's browser and WebSocket protocol."""

from dataclasses import dataclass
from hashlib import sha256
from http import HTTPStatus
import json
import logging
import math
from pathlib import Path
import queue
import threading
from urllib.parse import urlsplit

import mujoco
import numpy as np
from websockets.datastructures import Headers
from websockets.exceptions import ConnectionClosed, ConnectionClosedError, InvalidMessage
from websockets.http11 import Response
from websockets.sync.server import serve

from .head_commands import HeadPoseCommand
from .robot.resources import DISPLAY_ASSETS
from .simulation_force import ForceCommand, GrabCommand
from .web_kinematics import bind_model_kinematics


DEFAULT_MOTION_LIMITS = ((-.4, .4), (-.3, .3), (-1., 1.))


class _AbandonedHandshakeFilter(logging.Filter):
    """Keep peer cancellations from being reported as web viewer failures."""

    def filter(self, record):
        if record.getMessage() != "opening handshake failed" or not record.exc_info:
            return True
        error = record.exc_info[1]
        cause = error.__cause__
        # websockets also sends ordinary HTTP assets during the handshake.
        if isinstance(error, ConnectionClosedError) and isinstance(cause, ConnectionError):
            return False
        if isinstance(error, InvalidMessage) and isinstance(cause, EOFError):
            stream_error = cause.__cause__
            if isinstance(stream_error, EOFError) and str(stream_error).startswith("stream ends after 0 bytes,"):
                return False
        return True


_SERVER_LOGGER = logging.getLogger(f"{__name__}.server")
_SERVER_LOGGER.addFilter(_AbandonedHandshakeFilter())


@dataclass(frozen=True)
class MotionCommand:
    """Absolute body-frame twist; applying it replaces all three axes."""

    vx: float
    vy: float
    yaw_rate: float

    def __post_init__(self):
        for name in ("vx", "vy", "yaw_rate"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")

    def validate_limits(self, limits):
        for name, (lower, upper) in zip(("vx", "vy", "yaw_rate"), limits, strict=True):
            if not lower <= getattr(self, name) <= upper:
                raise ValueError(f"{name} must be in [{lower}, {upper}]")

    @classmethod
    def from_payload(cls, payload, limits=DEFAULT_MOTION_LIMITS):
        fields = {"vx", "vy", "yaw_rate"}
        if set(payload) != fields | {"type"} or payload["type"] != "motion":
            raise ValueError("Motion command requires vx, vy and yaw_rate")
        command = cls(**{name: payload[name] for name in fields})
        command.validate_limits(limits)
        return command


@dataclass(frozen=True)
class MotionLimitsCommand:
    """Set symmetric command bounds without requesting movement."""

    limits: tuple[float, float, float]

    @classmethod
    def from_payload(cls, payload):
        limits = payload.get("limits")
        if (set(payload) != {"type", "limits"} or payload["type"] != "motion_limits"
                or type(limits) is not list or len(limits) != 3
                or any(type(value) not in (int, float)
                       or not math.isfinite(value) or value < 0. for value in limits)):
            raise ValueError("Motion limits require three finite nonnegative numbers")
        return cls(tuple(float(value) for value in limits))


@dataclass(frozen=True)
class SimulationSpeedCommand:
    speed: float

    @classmethod
    def from_payload(cls, payload):
        if (set(payload) != {"type", "speed"} or payload["type"] != "speed"
                or type(payload["speed"]) not in (int, float)
                or payload["speed"] not in tuple(step / 20 for step in range(1, 21))):
            raise ValueError("Simulation speed must be 0.05 to 1.0 in 0.05 steps")
        return cls(float(payload["speed"]))


_COLLISION_PRIORITY = {"self": 1, "ground": 2, "shin": 3, "foot": 4}


def _geoms_can_collide(model: mujoco.MjModel, first: int, second: int) -> bool:
    """Return whether MuJoCo's contact masks allow this pair to collide."""
    return bool(
        int(model.geom_contype[first]) & int(model.geom_conaffinity[second])
        or int(model.geom_contype[second]) & int(model.geom_conaffinity[first])
    )


def _ground_category(body_name: str, geom_name: str) -> str:
    """Classify the support part with the contact-comparison colour convention."""
    name = f"{body_name} {geom_name}".lower()
    if "foot" in name or "sole" in name:
        return "foot"
    if "knee" in name or "shin" in name or body_name in {"leg", "leg_2"}:
        return "shin"
    return "ground"


def _collision_geometries(model: mujoco.MjModel):
    """Yield each enabled collision geom with its compiled contact category."""
    terrain_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'terrain')
    floors = [
        geom_id
        for geom_id in range(model.ngeom)
        if model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_PLANE
        or (terrain_body >= 0 and model.geom_bodyid[geom_id] == terrain_body)
    ]
    floor_ids = set(floors)
    for geom_id in range(model.ngeom):
        if geom_id in floor_ids:
            continue
        if not (model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]):
            continue
        body_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_id])
        )
        if not body_name or body_name == "world":
            continue
        geom_name = (
            mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        )
        category = (
            _ground_category(body_name, geom_name)
            if any(_geoms_can_collide(model, geom_id, floor) for floor in floors)
            else "self"
        )
        yield geom_id, body_name, category


def _set_highest_category(categories: dict[str, str], name: str, category: str) -> None:
    if _COLLISION_PRIORITY[category] > _COLLISION_PRIORITY.get(
        categories.get(name, ""), 0
    ):
        categories[name] = category


def collision_body_categories(model: mujoco.MjModel) -> dict[str, str]:
    """Map visual body names to their highest-priority collision category."""
    categories: dict[str, str] = {}
    for _geom_id, body_name, category in _collision_geometries(model):
        _set_highest_category(categories, body_name, category)
    return categories


def collision_mesh_categories(model: mujoco.MjModel) -> dict[str, str]:
    """Scope mesh colours to their body; shared servo assets span several roles."""
    categories: dict[str, str] = {}
    for geom_id, body_name, category in _collision_geometries(model):
        if model.geom_type[geom_id] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh_name = mujoco.mj_id2name(
            model, mujoco.mjtObj.mjOBJ_MESH, int(model.geom_dataid[geom_id])
        )
        if mesh_name:
            _set_highest_category(categories, f"{body_name}/{mesh_name}", category)
    return categories


STATIC_ROOT = Path(__file__).with_name("web") / "static"
REPLAY_VISUAL = STATIC_ROOT.parent / "display" / "robot_visual.glb"
MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
}
RECOVERY_POSES = ("home", "face_down", "face_up", "left_side", "right_side")
COMMAND_KEYS = frozenset({
    "up", "down", "left", "right", "a", "e", "z", "s", "h", "b", " ",
    "t", "reset", "pause", "clear_motion", "motion_release_x",
    "motion_release_y", "motion_release_yaw",
    *("motion_hold_" + key for key in ("up", "down", "left", "right", "a", "e")),
})


class WebViewerServer:
    """Run the original browser controls against one branch-local robot."""

    def __init__(self, model, host, port, motion_limits, head_controls, *,
                 recovery_poses=False, task_key=None, display_dir=None):
        self.host = host
        self.port = port
        self._commands = queue.SimpleQueue()
        self._stopped = threading.Event()
        self._lock = threading.Lock()
        self._state = None
        self._sequence = 0
        self._head_controls = head_controls
        self._command_keys = set(COMMAND_KEYS)
        if recovery_poses:
            self._command_keys.update(f"reset_pose_{pose}" for pose in RECOVERY_POSES)
        if task_key is not None:
            self._command_keys.add(task_key)

        if display_dir is None:
            visual, rig = REPLAY_VISUAL, DISPLAY_ASSETS[1]
        else:
            visual = display_dir / "robot_visual.glb"
            rig = display_dir / "robot_kinematics.json"
        self._assets = {
            f"/{path.relative_to(STATIC_ROOT).as_posix()}": path
            for path in STATIC_ROOT.rglob("*") if path.suffix in MIME_TYPES
        }
        self._assets["/"] = self._assets["/index.html"]
        self._visual = visual.read_bytes()
        if not self._visual.startswith(b"glTF"):
            raise ValueError(f"Invalid browser model {visual}")
        self._visual_etag = f'"{sha256(self._visual).hexdigest()}"'
        self._rig = json.dumps(bind_model_kinematics(json.loads(rig.read_text()), model)).encode()
        self._manifest = {
            "type": "manifest", "protocol": 3, "head_controls": head_controls,
            "velocity_only": True,
            "task_command": task_key,
            "recovery_poses": recovery_poses,
            "robots": [{
                "id": "current", "label": "WONDERDUCK",
                "asset": "/assets/robot_visual.glb", "kinematics": "/assets/robot_kinematics.json",
                "nq": int(model.nq),
                "collision_bodies": collision_body_categories(model),
                "collision_meshes": collision_mesh_categories(model),
            }],
        }
        self.set_motion_limits(motion_limits)

    def set_motion_limits(self, limits):
        with self._lock:
            self._limits = limits
            self._manifest["motion_limits"] = limits
            self._manifest_json = json.dumps(self._manifest)

    def __enter__(self):
        self._server = serve(
            self._connection, self.host, self.port, process_request=self._http,
            max_size=4096, compression=None, logger=_SERVER_LOGGER,
        )
        self.port = self._server.socket.getsockname()[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_exc):
        self._stopped.set()
        self._server.shutdown()
        self._thread.join()

    def is_running(self):
        return self._thread.is_alive()

    def publish(self, data, status):
        self._sequence += 1
        state = json.dumps({
            "type": "state", "sequence": self._sequence, "sim_time": round(float(data.time), 6),
            "robots": {"current": {"qpos": np.round(data.qpos, 8).tolist(), "status": status}},
        }, allow_nan=False)
        with self._lock:
            self._state = state

    def commands(self):
        while True:
            try:
                yield self._commands.get_nowait()
            except queue.Empty:
                return

    @staticmethod
    def _response(status, content, mime, *, etag=None):
        headers = Headers({
            "Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff",
        })
        if etag is not None:
            headers["ETag"] = etag
        if status != HTTPStatus.NOT_MODIFIED:
            headers["Content-Type"] = mime
            headers["Content-Length"] = str(len(content))
        return Response(status, status.phrase, headers, content)

    def _http(self, connection, request):
        path = urlsplit(request.path).path
        if path == "/ws":
            return None
        connection.close_timeout = None
        if path == "/manifest.json":
            with self._lock:
                manifest = self._manifest_json.encode()
            return self._response(HTTPStatus.OK, manifest, "application/json")
        if path == "/assets/robot_kinematics.json":
            return self._response(HTTPStatus.OK, self._rig, "application/json")
        if path == "/assets/robot_visual.glb":
            if self._visual_etag in request.headers.get_all("If-None-Match"):
                return self._response(HTTPStatus.NOT_MODIFIED, b"", "model/gltf-binary", etag=self._visual_etag)
            return self._response(HTTPStatus.OK, self._visual, "model/gltf-binary", etag=self._visual_etag)
        asset = self._assets.get(path)
        if asset is not None:
            return self._response(HTTPStatus.OK, asset.read_bytes(), MIME_TYPES[asset.suffix])
        return self._response(HTTPStatus.NOT_FOUND, b"Not found", "text/plain")

    def _connection(self, connection):
        if urlsplit(connection.request.path).path != "/ws":
            connection.close(code=1008, reason="Invalid WebSocket path")
            return
        last_state = None
        try:
            with self._lock:
                manifest = self._manifest_json
            connection.send(manifest)
            while not self._stopped.is_set():
                try:
                    raw = connection.recv(timeout=.01)
                    self._commands.put(self._decode(raw))
                except TimeoutError:
                    pass
                except ValueError as error:
                    connection.send(json.dumps({"type": "error", "message": str(error)}))
                with self._lock:
                    state = self._state
                if state is not None and state is not last_state:
                    connection.send(state)
                    last_state = state
        except ConnectionClosed:
            return

    def _decode(self, raw):
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            raise ValueError("Invalid simulator command")
        match payload.get("type"):
            case "command":
                key = payload.get("key")
                if isinstance(key, str) and key in self._command_keys:
                    return key
            case "motion":
                with self._lock:
                    limits = self._limits
                return MotionCommand.from_payload(payload, limits)
            case "motion_limits":
                return MotionLimitsCommand.from_payload(payload)
            case "speed":
                return SimulationSpeedCommand.from_payload(payload)
            case "head_pose":
                return HeadPoseCommand.from_payload(payload, self._head_controls)
            case "force":
                return ForceCommand.from_payload(payload)
            case "grab":
                command = GrabCommand.from_payload(payload)
                if command.robot_id == "current":
                    return command
        raise ValueError("Unsupported simulator command")
