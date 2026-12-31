#!/usr/bin/env python3
"""Capture intrinsics calibration photos on the End-of-Line station.

Drives the head's yaw/pitch steppers straight over CAN (TMCL to the two TMCM-1270 modules,
no ROS) through a bracket grid, and at every pose grabs one frame from each RTSP camera.
With --serial the photos go to <serial>_images/{zoom,context}/ next to this script, which
is where aprilgrid_detect.py looks by default:

    python3 intrinsics_photo_capture.py --serial vss_00000041
    python3 aprilgrid_detect.py --serial vss_00000041

(--out <dir> saves somewhere else; then pass the detector --images <dir>.)

An existing photo folder is an error; --overwrite deletes the old photos (only once homing
has succeeded, so a failed start keeps them) and captures new ones.

Addressing follows the slot the unit sits in (--slot, default 1):

    CAN interface   vcan<slot>                      (override with --can)
    zoom camera     rtsp://.../192.168.0.<slot>2    /snl/live/1/1  (full-resolution stream)
    context camera  rtsp://.../192.168.0.<slot>3    /snl/live/1/1

Camera login defaults to admin / dockware (override with --rtsp-password or $RTSP_PASSWORD).

Zoom lens: before moving, the zoom camera's lens is locked at --zoom (default 0.0 = wide)
through the Sunell SDK (sdk.bin, as the ROS sunell_camera_ctrl_cpp driver uses; looked for
next to this script, then in the vision workspace, or --sdk-lib). Intrinsics must be taken
at wide: the production zoom_camera_info_corrector scales the wide K by its magnification
table. Focus is then set to a fixed raw value, --focus (default 310: sharp on the board at
close range, measured on the EOL station). No autofocus. Zoom and focus
are read back at every pose and a drift is warned about. The manifest records zoom/focus
and a sharpness score (Laplacian variance) for every photo.
--no-lens leaves the lens alone.

The sweep region is --yaw-min/--yaw-max (default 35..215) and --pitch-min/--pitch-max
(default 1..90), split into --yaw-steps (16) / --pitch-steps (4) evenly spaced brackets:
64 poses. Axis limits are 0..230 and 0..95.

Motor safety -- a wrong command here can drive an axis into its hard stop:

  * Listens for 1s first and reports any other traffic on the motor CAN ids (e.g. ROS
    drivers polling through the MCU bridge). It only warns: it still runs. If a reply
    gets crossed with another master's, the run fails safe (readback or move check aborts).
  * Every TMCL command waits for the module's reply and checks its status byte.
  * Axis parameters are the ROS driver's (stepper_motor_ctrl_cpp dual_stepper_motor_params),
    except a slower speed; every one is read back and must match (currents and ramps to
    the module's rounding) before anything moves.
  * Both axes are homed (reference search mode 2, zero at the left switch) every run. The
    right switch position latched by the search must lie beyond the highest target.
  * Absolute moves only; every target is checked against the axis range up front and the
    run is refused rather than clamped.
  * Each move is confirmed (position-reached flag + actual position within tolerance) with
    a timeout. An unexpected limit switch, a timeout or any error stops both motors. (The
    left switch may stay pressed for the first few degrees when leaving it after homing.)
  * Ctrl-C / SIGTERM / any exception stops both motors (MST + reference-search stop).

Use --dry-run first to print the plan and the exact CAN frames without touching the bus,
and --jog on a new unit to home and make one small move on each axis.
"""

import argparse
import csv
import os
import shutil
import signal
import socket
import struct
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ── Axes (vision: stepper_motor_ctrl_cpp/config/dual_stepper_motor_params.yaml) ─────────

MICROSTEPS_PER_REV = 51200


@dataclass(frozen=True)
class Axis:
    name: str
    can_id: int  # TMCL request and reply id (tmcm_driver.yaml comm_tx_id / comm_rx_id)
    gear_ratio: float
    shaft_dir: int  # AP 251 reverse shaft
    max_deg: float  # ROS soft limit; 0 is the left switch after homing

    @property
    def usteps_per_deg(self) -> float:
        return self.gear_ratio * MICROSTEPS_PER_REV / 360.0

    def usteps(self, deg: float) -> int:
        return int(round(deg * self.usteps_per_deg))

    def deg(self, usteps: int) -> float:
        return usteps / self.usteps_per_deg

    def pps(self, deg_s: float) -> int:
        return int(round(abs(deg_s) * self.usteps_per_deg))


YAW = Axis("yaw", 0x004, 6.6666666667, 0, 230.0)
PITCH = Axis("pitch", 0x005, 5.3333333333, 1, 95.0)
AXES = (YAW, PITCH)

# ── TMCL ────────────────────────────────────────────────────────────────────────────

MST, MVP, SAP, GAP, RFS = 3, 4, 5, 6, 13
MVP_ABS = 0
RFS_START, RFS_STOP, RFS_STATUS = 0, 1, 2
STATUS_OK = (100, 101)
STATUS_TEXT = {
    1: "wrong checksum",
    2: "invalid command",
    3: "wrong type",
    4: "invalid value",
    5: "EEPROM locked",
    6: "command not available",
}

AP_ACTUAL_POS = 1
AP_POS_REACHED = 8
AP_RIGHT_SWITCH = 10
AP_LEFT_SWITCH = 11
AP_RIGHT_SWITCH_POS = 196  # latched by reference search, relative to the new zero
AP_LAST_REF_POS = 197  # position just before the zero reset (left drift)

POS_TOLERANCE_DEG = 0.05
# Default sweep (deg), dialed in on the EOL station: min, max, brackets.
DEFAULT_SWEEP = {"yaw": (35.0, 215.0, 16), "pitch": (1.0, 90.0, 4)}
# Homing leaves both axes on the left switch, and how far one travels before the switch lets
# go varies from unit to unit. Below these angles a pressed left switch is not an error:
LEFT_SWITCH_GRACE_DEG = 0.5  # moving towards the switch
LEFT_SWITCH_RELEASE_DEG = 5.0  # moving away from it, or holding still


def axis_parameters(axis: Axis, speed_deg_s: float, accel_deg_s2: float):
    """(AP number, value, meaning) -- mirrors StepperMotorCtrl::configure_motor()."""
    return [
        (4, axis.pps(speed_deg_s), f"max velocity {speed_deg_s:g} deg/s"),
        (5, axis.pps(accel_deg_s2), f"max acceleration {accel_deg_s2:g} deg/s^2"),
        (17, axis.pps(accel_deg_s2), f"max deceleration {accel_deg_s2:g} deg/s^2"),
        (16, 0, "V1 = 0 (trapezoidal ramp)"),
        (6, 254, "max current"),
        (7, 60, "standby (braking) current"),
        (24, 1, "right limit switch polarity"),
        (25, 1, "left limit switch polarity"),
        (26, 0, "soft stop off"),
        (193, 2, "reference search mode 2 (right, then left; zero at left)"),
        (251, axis.shaft_dir, "shaft direction"),
        (12, 0, "right limit switch ENABLED"),
        (13, 0, "left limit switch ENABLED"),
    ]


CURRENT_APS = (6, 7)  # stored as 0..31 current-scale steps (8 units each): 254 reads 248
RAMP_APS = (4, 5, 17)  # converted to internal units and back: 47407 reads 47381
RAMP_READBACK_TOL = 0.01  # relative


def readback_ok(ap: int, wrote: int, got: int) -> bool:
    """The module quantizes currents and ramp values; everything else must match exactly."""
    if ap in CURRENT_APS:
        return wrote - 8 < got <= wrote
    if ap in RAMP_APS:
        return abs(got - wrote) <= RAMP_READBACK_TOL * abs(wrote)
    return got == wrote


class TmclError(RuntimeError):
    pass


CAN_FRAME = struct.Struct("=IB3x8s")


def tmcl_payload(cmd: int, typ: int, value: int) -> bytes:
    return bytes([cmd, typ, 0]) + struct.pack(">i", value)


class TmclBus:
    """Request/reply TMCL over a SocketCAN interface (stdlib socket, no python-can)."""

    def __init__(self, ifname: str, timeout_s: float = 0.1, retries: int = 3):
        self.timeout_s = timeout_s
        self.retries = retries
        self.lock = threading.Lock()
        self.sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
        filters = b"".join(struct.pack("=II", a.can_id, socket.CAN_SFF_MASK) for a in AXES)
        self.sock.setsockopt(socket.SOL_CAN_RAW, socket.CAN_RAW_FILTER, filters)
        try:
            self.sock.bind((ifname,))
        except OSError as e:
            raise SystemExit(f"cannot open CAN interface {ifname!r}: {e}") from None

    def close(self):
        self.sock.close()

    def _send(self, can_id: int, data: bytes):
        self.sock.send(CAN_FRAME.pack(can_id, len(data), data.ljust(8, b"\0")))

    def _recv(self, timeout_s: float):
        """One frame as (can_id, data), or None on timeout."""
        self.sock.settimeout(max(timeout_s, 1e-4))
        try:
            raw = self.sock.recv(CAN_FRAME.size)
        except socket.timeout:
            return None
        can_id, dlc, data = CAN_FRAME.unpack(raw)
        return can_id & socket.CAN_SFF_MASK, data[:dlc]

    def frames_seen(self, seconds: float) -> int:
        """Count frames on the motor ids during a quiet listen (nothing is sent)."""
        n, end = 0, time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            if self._recv(left) is not None:
                n += 1
        return n

    def cmd(self, axis: Axis, cmd: int, typ: int, value: int = 0) -> int:
        """Send one TMCL command and return the reply value; raises on error or silence."""
        payload = tmcl_payload(cmd, typ, value)
        with self.lock:
            for _ in range(self.retries):
                while self._recv(0) is not None:  # drop stale replies
                    pass
                self._send(axis.can_id, payload)
                end = time.monotonic() + self.timeout_s
                while (left := end - time.monotonic()) > 0:
                    frame = self._recv(left)
                    if frame is None:
                        break
                    can_id, data = frame
                    # Reply: [module address, status, command, value(4, big-endian)]
                    if can_id != axis.can_id or len(data) != 7:
                        continue
                    if data[0] != axis.can_id or data[2] != cmd:
                        continue
                    status = data[1]
                    if status not in STATUS_OK:
                        raise TmclError(
                            f"{axis.name}: TMCL cmd {cmd} type {typ} value {value} rejected, "
                            f"status {status} ({STATUS_TEXT.get(status, 'unknown')})"
                        )
                    return struct.unpack(">i", data[3:7])[0]
        raise TmclError(
            f"{axis.name}: no reply from CAN id 0x{axis.can_id:03X} to TMCL cmd {cmd} "
            f"type {typ} ({self.retries} tries)"
        )

    # Conveniences
    def gap(self, axis: Axis, ap: int) -> int:
        return self.cmd(axis, GAP, ap)

    def sap(self, axis: Axis, ap: int, value: int):
        self.cmd(axis, SAP, ap, value)


def stop_all(bus: TmclBus):
    """Best effort: stop motion and any reference search on both axes."""
    for axis in AXES:
        for cmd, typ in ((MST, 0), (RFS, RFS_STOP)):
            try:
                bus.cmd(axis, cmd, typ)
            except Exception as e:  # keep going: the other axis must still be stopped
                if cmd == MST:
                    print(f"  WARNING: stop command to {axis.name} failed: {e}", file=sys.stderr)


# ── Motion ─────────────────────────────────────────────────────────────────────────


def configure(bus: TmclBus, speed: float, accel: float):
    for axis in AXES:
        params = axis_parameters(axis, speed, accel)
        for ap, value, _ in params:
            bus.sap(axis, ap, value)
        bad = []
        for ap, value, meaning in params:
            got = bus.gap(axis, ap)
            if not readback_ok(ap, value, got):
                bad.append(f"AP {ap} ({meaning}): wrote {value}, reads {got}")
        if bad:
            raise TmclError(f"{axis.name} configuration did not take:\n  " + "\n  ".join(bad))
        print(f"  {axis.name}: {len(params)} axis parameters set and verified")


def home(bus: TmclBus, max_targets: dict, timeout_s: float = 60.0):
    for axis in AXES:
        bus.cmd(axis, RFS, RFS_START)
    print(f"  reference search started on both axes (timeout {timeout_s:g}s)")
    t0 = time.monotonic()
    pending = list(AXES)
    while pending:
        time.sleep(0.2)
        if time.monotonic() - t0 > timeout_s:
            raise TmclError(f"homing timed out on {', '.join(a.name for a in pending)}")
        pending = [a for a in pending if bus.cmd(a, RFS, RFS_STATUS) != 0]
    print(f"  homed in {time.monotonic() - t0:.1f}s")
    for axis in AXES:
        pos = axis.deg(bus.gap(axis, AP_ACTUAL_POS))
        right = axis.deg(bus.gap(axis, AP_RIGHT_SWITCH_POS))
        drift = axis.deg(bus.gap(axis, AP_LAST_REF_POS))
        print(
            f"  {axis.name}: at {pos:.3f} deg, right switch at {right:.2f} deg, "
            f"left-switch drift since last zero {drift:.3f} deg"
        )
        if abs(pos) > POS_TOLERANCE_DEG:
            raise TmclError(f"{axis.name} is at {pos:.3f} deg after homing, expected 0")
        if right <= max_targets[axis]:
            raise TmclError(
                f"{axis.name} right switch found at {right:.2f} deg, not beyond the highest "
                f"target {max_targets[axis]:.2f} deg -- refusing to move (check shaft "
                "direction and switch wiring)"
            )


def move_to(bus: TmclBus, targets: dict, speed: float, accel: float):
    """Absolute move of one or both axes; returns actual positions in degrees."""
    goal = {}
    for axis, deg in targets.items():
        if not 0.0 <= deg <= axis.max_deg:
            raise TmclError(f"{axis.name} target {deg} deg outside 0..{axis.max_deg}")
        goal[axis] = axis.usteps(deg)
    start = {axis: axis.deg(bus.gap(axis, AP_ACTUAL_POS)) for axis in goal}
    left_ok_below = {
        axis: LEFT_SWITCH_RELEASE_DEG
        if targets[axis] >= start[axis] - POS_TOLERANCE_DEG
        else LEFT_SWITCH_GRACE_DEG
        for axis in goal
    }
    for axis, us in goal.items():
        bus.cmd(axis, MVP, MVP_ABS, us)
    travel = max(abs(targets[a] - start[a]) for a in goal)
    timeout_s = travel / speed + 2 * speed / accel + 3.0
    t0 = time.monotonic()
    pending, actual = dict(goal), {}
    while pending:
        time.sleep(0.05)
        for axis, us in list(pending.items()):
            pos = bus.gap(axis, AP_ACTUAL_POS)
            if bus.gap(axis, AP_RIGHT_SWITCH):
                raise TmclError(f"{axis.name} RIGHT limit switch hit moving to {targets[axis]}")
            if axis.deg(pos) > left_ok_below[axis] and bus.gap(axis, AP_LEFT_SWITCH):
                raise TmclError(
                    f"{axis.name} LEFT limit switch pressed at {axis.deg(pos):.2f} deg, moving "
                    f"from {start[axis]:.2f} to {targets[axis]:.2f}"
                )
            if bus.gap(axis, AP_POS_REACHED):
                pos = bus.gap(axis, AP_ACTUAL_POS)
                if abs(axis.deg(pos - us)) > POS_TOLERANCE_DEG:
                    raise TmclError(
                        f"{axis.name} reports target reached but is at {axis.deg(pos):.3f} "
                        f"deg, commanded {targets[axis]:.3f}"
                    )
                actual[axis] = axis.deg(pos)
                del pending[axis]
        if pending and time.monotonic() - t0 > timeout_s:
            where = ", ".join(
                f"{a.name} at {a.deg(bus.gap(a, AP_ACTUAL_POS)):.2f} of {targets[a]:.2f}"
                for a in pending
            )
            raise TmclError(f"move timed out after {timeout_s:.1f}s: {where}")
    return actual


# ── Cameras ────────────────────────────────────────────────────────────────────────


class StreamReader(threading.Thread):
    """Decodes an RTSP stream continuously and keeps only the newest frame."""

    def __init__(self, name: str, url: str, shown_url: str):
        super().__init__(daemon=True, name=f"rtsp-{name}")
        self.cam, self.url, self.shown_url = name, url, shown_url
        self.cond = threading.Condition()
        self.frame, self.stamp, self.count = None, 0.0, 0
        self.stopping = False

    def run(self):
        import cv2

        while not self.stopping:
            cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
            if not cap.isOpened():
                print(f"  [{self.cam}] cannot open {self.shown_url}, retrying", file=sys.stderr)
                time.sleep(2.0)
                continue
            while not self.stopping:
                ok, frame = cap.read()
                if not ok:
                    print(f"  [{self.cam}] stream dropped, reconnecting", file=sys.stderr)
                    break
                with self.cond:
                    self.frame, self.stamp = frame, time.monotonic()
                    self.count += 1
                    self.cond.notify_all()
            cap.release()

    def frame_after(self, t: float, timeout_s: float):
        """First frame that arrived after monotonic time t, or None."""
        end = time.monotonic() + timeout_s
        with self.cond:
            while self.stamp <= t:
                left = end - time.monotonic()
                if left <= 0:
                    return None
                self.cond.wait(left)
            return self.frame, self.stamp


# Everything the capture writes into its output folder (the detector adds report/ and
# debug_images/ inside the camera folders); --overwrite deletes only these.
OUTPUT_ENTRIES = {"zoom", "context", "manifest.csv"}


def camera_urls(slot: int, user: str, password: str, stream: int):
    urls = {}
    for cam, host in (("zoom", 2), ("context", 3)):
        hostpart = f"192.168.0.{slot}{host}:554/snl/live/1/{stream}"
        urls[cam] = (f"rtsp://{user}:{password}@{hostpart}", f"rtsp://{user}:***@{hostpart}")
    return urls


def sharpness(frame) -> float:
    """Variance of the Laplacian on a ~1000 px copy: a relative focus score (higher = sharper)."""
    import cv2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    f = 1000 / max(gray.shape)
    if f < 1:
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# ── Zoom lens (Sunell SDK, as vision: sunell_camera_ctrl_cpp) ──────────────────────────
#
# The production zoom_camera_info_corrector takes the calibrated zoom K as the WIDE (zoom
# 0.0) reference and scales it by the magnification table, so the intrinsics photos must
# be taken at zoom 0.0. The lens is locked there; focus is what keeps them sharp.

LENS_PORT = 30001
ZOOM_RAW_MIN, ZOOM_RAW_MAX = 100, 4000  # sunell_camera_ctrl_params min/max_zoom_steps
ZOOM_TOL_RAW = 15
FOCUS_TOL_RAW = 8  # raw focus jitter at rest (ROS af_move_tolerance)
FOCUS_RAW_DEFAULT = 310  # sharp on the close-range board at zoom 0.0 (EOL station)
SDK_LIB_NAME = "sdk.bin"
SDK_SUBDIR = "lib/sunell_camera_ctrl_cpp/sdk_lib"


class LensError(RuntimeError):
    pass


def find_sdk_lib(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit if explicit.is_file() else None
    home = Path.home()
    candidates = [
        Path(__file__).resolve().parent / SDK_LIB_NAME,
        home / "dockware/vision/vision-workspace/install/sunell_camera_ctrl_cpp" / SDK_SUBDIR,
        home / "dockware/vision/vision-workspace/src/sunell_camera_ctrl_cpp/sdk_lib",
        Path("/opt/ros_ws/install/sunell_camera_ctrl_cpp") / SDK_SUBDIR,
    ]
    for c in candidates:
        c = c if c.name == SDK_LIB_NAME else c / SDK_LIB_NAME
        if c.is_file():
            return c
    return None


class ZoomLens:
    """Zoom/focus of the Sunell zoom camera through the vendor SDK (ctypes)."""

    def __init__(self, lib_path: Path, ip: str, port: int, user: str, password: str):
        import ctypes as C

        self.C = C
        lib = C.CDLL(str(lib_path))
        lib.sdks_dev_init.argtypes = [C.c_char_p]
        lib.sdks_dev_conn.argtypes = [
            C.c_char_p,
            C.c_ushort,
            C.c_char_p,
            C.c_char_p,
            C.c_void_p,
            C.c_void_p,
        ]
        for name in ("sdks_dev_open_ptz", "sdks_dev_close_ptz", "sdks_dev_conn_close"):
            getattr(lib, name).argtypes = [C.c_uint]
        for name in ("sdks_dev_ptz_get_zoom", "sdks_dev_ptz_get_focus"):
            getattr(lib, name).argtypes = [C.c_uint, C.c_int, C.POINTER(C.c_int)]
        for name in ("sdks_dev_ptz_set_zoom", "sdks_dev_ptz_set_focus", "sdks_dev_ptz_focus"):
            getattr(lib, name).argtypes = [C.c_uint, C.c_int, C.c_int]
        lib.sdks_dev_quit.restype = None
        self.lib, self.handle, self.ptz = lib, 0, False
        if lib.sdks_dev_init(b"") != 0:
            raise LensError("Sunell SDK init failed")
        handle = lib.sdks_dev_conn(ip.encode(), port, user.encode(), password.encode(), None, None)
        if handle <= 0:
            self.close()
            raise LensError(f"cannot log in to the zoom camera at {ip}:{port} (ret {handle})")
        self.handle = handle
        ret = lib.sdks_dev_open_ptz(handle)
        if ret != 0:
            self.close()
            raise LensError(f"zoom camera PTZ not ready (ret {ret})")
        self.ptz = True

    def close(self):
        if self.ptz:
            self.lib.sdks_dev_close_ptz(self.handle)
            self.ptz = False
        if self.handle:
            self.lib.sdks_dev_conn_close(self.handle)
            self.handle = 0
        if self.lib is not None:
            self.lib.sdks_dev_quit()
            self.lib = None

    def _get(self, fn) -> int:
        v = self.C.c_int(0)
        ret = fn(self.handle, 1, self.C.byref(v))
        if ret != 0:
            raise LensError(f"{fn.__name__} failed (ret {ret})")
        return v.value

    def zoom(self) -> int:
        return self._get(self.lib.sdks_dev_ptz_get_zoom)

    def focus(self) -> int:
        return self._get(self.lib.sdks_dev_ptz_get_focus)

    def set_zoom(self, raw: int, timeout_s: float = 20.0) -> int:
        ret = self.lib.sdks_dev_ptz_set_zoom(self.handle, 1, raw)
        if ret != 0:
            raise LensError(f"set zoom {raw} failed (ret {ret})")
        end, last = time.monotonic() + timeout_s, None
        while time.monotonic() < end:
            time.sleep(0.2)
            z = self.zoom()
            if abs(z - raw) <= ZOOM_TOL_RAW and z == last:
                return z
            last = z
        raise LensError(f"zoom did not reach {raw} in {timeout_s:g}s (at {last})")

    def set_focus(self, raw: int, timeout_s: float = 10.0) -> int:
        ret = self.lib.sdks_dev_ptz_set_focus(self.handle, 1, raw)
        if ret != 0:
            raise LensError(f"set focus {raw} failed (ret {ret})")
        end, last = time.monotonic() + timeout_s, None
        while time.monotonic() < end:
            time.sleep(0.2)
            f = self.focus()
            if abs(f - raw) <= FOCUS_TOL_RAW and f == last:
                return f
            last = f
        raise LensError(f"focus did not reach {raw} in {timeout_s:g}s (at {last})")


def zoom_raw(zoom: float) -> int:
    return round(ZOOM_RAW_MIN + zoom * (ZOOM_RAW_MAX - ZOOM_RAW_MIN))


# ── Plan ───────────────────────────────────────────────────────────────────────────


def bracket_grid(args):
    yaws = np.linspace(args.yaw_min, args.yaw_max, args.yaw_steps)
    pitches = np.linspace(args.pitch_min, args.pitch_max, args.pitch_steps)
    poses = []
    for i, p in enumerate(pitches):  # serpentine: yaw sweeps back and forth
        for y in yaws if i % 2 == 0 else yaws[::-1]:
            poses.append((float(y), float(p)))
    return yaws, pitches, poses


def print_plan(args, yaws, pitches, poses, can_if, urls):
    print(
        f"slot {args.slot}   CAN {can_if}   yaw id 0x{YAW.can_id:03X}   pitch id 0x"
        f"{PITCH.can_id:03X}"
    )
    for cam, (_, shown) in urls.items():
        print(f"  {cam:8s}{shown}")
    print(f"yaw   {len(yaws)} brackets: " + " ".join(f"{v:.1f}" for v in yaws))
    print(f"pitch {len(pitches)} brackets: " + " ".join(f"{v:.1f}" for v in pitches))
    print(
        f"{len(poses)} poses, settle {args.settle:g}s, speed {args.speed:g} deg/s, "
        f"accel {args.accel:g} deg/s^2"
    )


def print_dry_run(args, poses):
    def frame(axis, cmd, typ, value):
        return f"cansend <if> {axis.can_id:03X}#{tmcl_payload(cmd, typ, value).hex().upper()}"

    print("\nconfiguration (each is read back with GAP and must match):")
    for axis in AXES:
        for ap, value, meaning in axis_parameters(axis, args.speed, args.accel):
            print(f"  {frame(axis, SAP, ap, value)}   {axis.name}: {meaning} = {value}")
    print("\nhoming:")
    for axis in AXES:
        print(f"  {frame(axis, RFS, RFS_START, 0)}   {axis.name}: reference search start")
    print("\nmoves (absolute, microsteps):")
    for i, (y, p) in enumerate(poses):
        print(
            f"  {i:3d}  yaw {y:6.2f} -> {frame(YAW, MVP, MVP_ABS, YAW.usteps(y))}   "
            f"pitch {p:5.2f} -> {frame(PITCH, MVP, MVP_ABS, PITCH.usteps(p))}"
        )
    print("\ndry run: nothing was sent")


# ── Main ───────────────────────────────────────────────────────────────────────────


def _sigterm(signum, frame):
    raise KeyboardInterrupt


def normalize_serial(serial: str) -> str:
    """'vss_00000041', '00000041' or '41' -> 'vss_00000041' (same as calibrate.py's)."""
    s = serial.strip()
    return f"vss_{int(s):08d}" if s.isdigit() else s


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--serial",
        help="unit serial (vss_00000041, 00000041 or 41); photos go to <serial>_images/ "
        "next to this script, where aprilgrid_detect.py --serial finds them",
    )
    parser.add_argument("--out", type=Path, help="output folder instead (gets zoom/ and context/)")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="delete the photos already in the output folder and capture new ones (deleted "
        "only once homing succeeds); without it an existing photo folder is an error",
    )
    parser.add_argument(
        "--slot",
        type=int,
        default=1,
        help="EOL slot, sets the CAN interface and camera IPs (default 1)",
    )
    parser.add_argument("--can", help="CAN interface (default vcan<slot>)")
    for axis in AXES:
        lo, hi, steps = DEFAULT_SWEEP[axis.name]
        parser.add_argument(
            f"--{axis.name}-steps", type=int, default=steps, help=f"default {steps}"
        )
        parser.add_argument(
            f"--{axis.name}-min",
            type=float,
            default=lo,
            help=f"lowest {axis.name} bracket, deg (default {lo:g}, limit 0)",
        )
        parser.add_argument(
            f"--{axis.name}-max",
            type=float,
            default=hi,
            help=f"highest {axis.name} bracket, deg (default {hi:g}, limit {axis.max_deg:g})",
        )
    parser.add_argument("--settle", type=float, default=1.5, help="seconds still before capture")
    parser.add_argument("--speed", type=float, default=30.0, help="deg/s (ROS uses 100)")
    parser.add_argument("--accel", type=float, default=50.0, help="deg/s^2 (ROS uses 100)")
    parser.add_argument("--rtsp-user", default="admin")
    parser.add_argument(
        "--rtsp-password",
        default=os.environ.get("RTSP_PASSWORD", "dockware"),
        help="camera password (default $RTSP_PASSWORD, else dockware)",
    )
    parser.add_argument(
        "--stream", type=int, default=1, help="RTSP stream number, 1 = full resolution"
    )
    parser.add_argument(
        "--zoom",
        type=float,
        default=0.0,
        help="zoom lens position 0..1 to lock (default 0.0 = wide, what the production "
        "zoom model expects the calibration at)",
    )
    parser.add_argument(
        "--focus",
        type=int,
        default=FOCUS_RAW_DEFAULT,
        help=f"raw lens focus to set and hold (default {FOCUS_RAW_DEFAULT})",
    )
    parser.add_argument("--no-lens", action="store_true", help="leave the zoom camera's lens alone")
    parser.add_argument(
        "--sdk-lib",
        type=Path,
        help=f"Sunell SDK library (default: {SDK_LIB_NAME} next to this script, else the "
        "vision workspace's sunell_camera_ctrl_cpp)",
    )
    parser.add_argument("--dry-run", action="store_true", help="print plan and frames, no I/O")
    parser.add_argument(
        "--jog", action="store_true", help="home, move each axis 5 deg and back, then exit"
    )
    parser.add_argument("--yes", action="store_true", help="skip the clear-the-area prompt")
    args = parser.parse_args()
    if args.serial:
        args.serial = normalize_serial(args.serial)
        if args.out is None:
            args.out = Path(__file__).resolve().parent / f"{args.serial}_images"
    if not (args.dry_run or args.jog) and args.out is None:
        parser.error("--serial is required (or --out <dir>)")
    if args.speed <= 0 or args.speed > 100 or args.accel <= 0 or args.accel > 100:
        parser.error("--speed and --accel must be in (0, 100], the ROS driver's limits")
    if not 0.0 <= args.zoom <= 1.0:
        parser.error("--zoom must be in 0..1")
    if args.yaw_steps < 2 or args.pitch_steps < 2:
        parser.error("need at least 2 steps per axis")
    for axis in AXES:
        lo, hi = getattr(args, f"{axis.name}_min"), getattr(args, f"{axis.name}_max")
        if not 0.0 <= lo < hi <= axis.max_deg:
            parser.error(
                f"need 0 <= --{axis.name}-min < --{axis.name}-max <= {axis.max_deg:g} "
                f"(got {lo:g}..{hi:g})"
            )
    return args


def main():
    args = parse_args()
    can_if = args.can or f"vcan{args.slot}"
    yaws, pitches, poses = bracket_grid(args)
    urls = camera_urls(args.slot, args.rtsp_user, args.rtsp_password, args.stream)
    print_plan(args, yaws, pitches, poses, can_if, urls)
    if args.out is not None:
        print(f"output: {args.out}/{{zoom,context}}")
    if not args.no_lens and not args.jog:
        focus = f"raw {args.focus}"
        print(f"zoom lens: lock zoom {args.zoom:g} (raw {zoom_raw(args.zoom)}), focus {focus}")
        if args.zoom != 0.0:
            print(
                "  WARNING: the production zoom model expects intrinsics at zoom 0.0 -- a "
                "calibration at another zoom will be wrong there"
            )
    if args.dry_run:
        print_dry_run(args, poses)
        return

    if not args.jog:
        out_dirs = {cam: args.out / cam for cam in urls}
        old = sorted(args.out.iterdir()) if args.out.exists() else []
        if old and not args.overwrite:
            raise SystemExit(
                f"{args.out} already has photos -- pass --overwrite to delete them and "
                "capture new ones, or --out <new folder>"
            )
        foreign = [e.name for e in old if e.name not in OUTPUT_ENTRIES]
        if foreign:
            raise SystemExit(
                f"{args.out} holds files this script did not write ({', '.join(foreign)}) "
                "-- not deleting it; move them or use --out <new folder>"
            )
        if old:
            print(f"--overwrite: the photos in {args.out} will be deleted once homing succeeds")

    signal.signal(signal.SIGTERM, _sigterm)
    bus = TmclBus(can_if)
    readers = []
    lens = None
    moved = False
    try:
        print(f"\nlistening on {can_if} for 1s ...")
        busy = bus.frames_seen(1.0)
        if busy:
            print(
                f"  note: {busy} frames on the motor ids from another sender "
                "(ROS drivers?) -- continuing anyway"
            )
        for axis in AXES:
            bus.gap(axis, AP_ACTUAL_POS)
        print("  both motor modules answer")

        if not args.jog:
            import cv2  # noqa: F401  (fail before motion if OpenCV is missing)

            os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")
            for cam, (url, shown) in urls.items():
                reader = StreamReader(cam, url, shown)
                reader.start()
                readers.append(reader)
            for reader in readers:
                got = reader.frame_after(0.0, 20.0)
                if got is None:
                    raise SystemExit(f"no frames from {reader.cam} ({reader.shown_url})")
                h, w = got[0].shape[:2]
                print(f"  {reader.cam}: {w}x{h} frames arriving")

            if not args.no_lens:
                lens = open_lens(args)

        print("\nconfiguring motors")
        configure(bus, args.speed, args.accel)

        if not args.yes:
            input("\nBoth axes will now home and sweep. Clear the area, then press Enter ")
        moved = True
        print("homing")
        home(bus, {YAW: float(yaws.max()), PITCH: float(pitches.max())})
        park = {YAW: float(yaws.min()), PITCH: float(pitches.min())}

        if args.jog:
            for axis in AXES:
                for deg in (park[axis] + 5.0, park[axis]):
                    pos = move_to(bus, {axis: deg}, args.speed, args.accel)[axis]
                    print(f"  {axis.name} -> {deg:.2f} deg, at {pos:.3f}")
            print("jog complete")
            return

        for e in old:  # --overwrite; only entries this script writes (checked above)
            if e.is_dir():
                shutil.rmtree(e)
            else:
                e.unlink()
        if old:
            print(f"deleted the old photos in {args.out}")
        for d in out_dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        manifest = (args.out / "manifest.csv").open("w", newline="")
        log = csv.writer(manifest)
        log.writerow(
            [
                "index",
                "yaw_cmd",
                "pitch_cmd",
                "yaw_deg",
                "pitch_deg",
                "camera",
                "file",
                "frame_age_s",
                "zoom_raw",
                "focus_raw",
                "sharpness",
            ]
        )
        t_start = time.monotonic()
        import cv2

        for i, (y, p) in enumerate(poses):
            actual = move_to(bus, {YAW: y, PITCH: p}, args.speed, args.accel)
            settled = time.monotonic() + args.settle
            lens_cols, lens_note = ["", ""], ""
            if lens is not None:
                z, f = lens.zoom(), lens.focus()
                lens_cols = [z, f]
                if abs(z - lens.zoom_set) > ZOOM_TOL_RAW or abs(f - lens.focus_set) > FOCUS_TOL_RAW:
                    lens_note = (
                        f"  WARNING lens drifted: zoom {z} (set {lens.zoom_set}), focus {f} "
                        f"(set {lens.focus_set}) -- is something else driving the zoom camera?"
                    )
            time.sleep(max(0.0, settled - time.monotonic()))
            saved = []
            for reader in readers:
                got = reader.frame_after(settled, 5.0)
                if got is None:
                    raise SystemExit(f"{reader.cam}: no fresh frame at pose {i}")
                frame, stamp = got
                sharp = sharpness(frame)
                name = f"{i:03d}_y{y:06.2f}_p{p:05.2f}.png"
                cv2.imwrite(str(out_dirs[reader.cam] / name), frame)
                age = time.monotonic() - stamp
                log.writerow(
                    [
                        i,
                        f"{y:.3f}",
                        f"{p:.3f}",
                        f"{actual[YAW]:.3f}",
                        f"{actual[PITCH]:.3f}",
                        reader.cam,
                        name,
                        f"{age:.3f}",
                        *(lens_cols if reader.cam == "zoom" else ["", ""]),
                        f"{sharp:.1f}",
                    ]
                )
                saved.append(f"{reader.cam}(sharp {sharp:.0f})")
            manifest.flush()
            print(
                f"  [{i + 1:3d}/{len(poses)}] yaw {actual[YAW]:6.2f}  pitch "
                f"{actual[PITCH]:5.2f}  saved {' '.join(saved)}{lens_note}"
            )
        manifest.close()

        print("parking")
        move_to(bus, park, args.speed, args.accel)
        print(f"\ndone: {len(poses)} poses in {time.monotonic() - t_start:.0f}s -> {args.out}")
        default_out = Path(__file__).resolve().parent / f"{args.serial}_images"
        if args.serial and args.out == default_out:
            print(f"next: python3 aprilgrid_detect.py --serial {args.serial}")
        else:
            print(
                f"next: python3 aprilgrid_detect.py --serial {args.serial or '<serial>'} "
                f"--images {args.out}"
            )
    except (TmclError, LensError, KeyboardInterrupt) as e:
        print(f"\nABORT: {str(e) or 'interrupted'}", file=sys.stderr)
        raise SystemExit(1) from None
    finally:
        if moved:
            print("stopping both motors")
            stop_all(bus)
        bus.close()
        if lens is not None:
            lens.close()
        stop_readers(readers)


def open_lens(args) -> "ZoomLens":
    """Connect to the zoom camera's lens and lock the zoom (and a fixed focus, if given)."""
    lib = find_sdk_lib(args.sdk_lib)
    if lib is None:
        raise SystemExit(
            f"Sunell SDK ({SDK_LIB_NAME}) not found -- put it next to this script or pass "
            "--sdk-lib <path>; --no-lens skips lens control"
        )
    ip = f"192.168.0.{args.slot}2"
    for attempt in range(3):  # the ROS driver also retries: PTZ is often not ready at first
        try:
            lens = ZoomLens(lib, ip, LENS_PORT, args.rtsp_user, args.rtsp_password)
            break
        except LensError as e:
            if attempt == 2:
                raise LensError(f"{e} -- --no-lens skips lens control") from None
            print(f"  zoom lens: {e}, retrying")
            time.sleep(2.0)
    try:
        before = lens.zoom(), lens.focus()
        # Zoom first: moving the zoom can drag the focus with it.
        lens.zoom_set = lens.set_zoom(zoom_raw(args.zoom))
        lens.focus_set = lens.set_focus(args.focus)
        print(
            f"  zoom lens: zoom {before[0]} -> {lens.zoom_set}, "
            f"focus {before[1]} -> {lens.focus_set}"
        )
    except BaseException:
        lens.close()
        raise
    return lens


def stop_readers(readers, timeout_s: float = 3.0):
    """Stop the RTSP threads before Python shuts down.

    Interpreter teardown while a daemon thread is inside FFmpeg's blocking read is what
    hangs or crashes on exit, so wait for each reader to release its stream. A stream that
    is wedged mid-read never returns: then flush and hard-exit with the run's status.
    """
    for reader in readers:
        reader.stopping = True
    end = time.monotonic() + timeout_s
    for reader in readers:
        reader.join(max(0.0, end - time.monotonic()))
    stuck = [r.cam for r in readers if r.is_alive()]
    if not stuck:
        return
    print(f"  {', '.join(stuck)} stream did not close; exiting anyway", file=sys.stderr)
    exc = sys.exc_info()[1]
    if exc is None:
        code = 0
    elif isinstance(exc, SystemExit):
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        if exc.code is not None and not isinstance(exc.code, int):
            print(exc.code, file=sys.stderr)
    else:
        code = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


if __name__ == "__main__":
    main()
