#!/usr/bin/env python3
"""
Remote G1 arm teleoperation via HMR2 body pose estimation.

Identical inference/control pipeline to realtime_teleop_g1.py, but pulls
video frames from a remote WebSocket relay instead of a local camera.

Pipeline:
  Browser webcam → WS relay → THIS SCRIPT → YOLO → HMR2 → SMPL body_pose
  → SMPLXToG1Retargeter._retarget_body()
  → G1 shoulder + elbow joints (indices 15-18 left, 22-25 right)
  → Unitree G1 low-level control at 500 Hz

Run from the remote-teleop directory:
  conda activate teleop
  python remote_teleop_g1.py eno1 --relay ws://192.168.1.5:8765
  python remote_teleop_g1.py eno1 --relay ws://192.168.1.5:8765 --countdown 600

Preview mode (no robot needed — shows estimated joint angles on screen):
  python remote_teleop_g1.py --no-robot --relay ws://localhost:8765
"""

import os
import argparse
import asyncio
import time
import threading
import queue

import cv2
import numpy as np
import torch
import websockets
from loguru import logger
from ultralytics import YOLO

from lib.models.preproc.extractor import FeatureExtractor
from lib.models.preproc.backbone.utils import process_image
from retargeting.smplx_to_g1 import SMPLXToG1Retargeter

# ── Constants ─────────────────────────────────────────────────────────────────
_HERE        = os.path.dirname(os.path.abspath(__file__))
URDF_PATH    = os.path.join(_HERE, 'g1.urdf')

DEVICE       = 'cuda'
BBOX_CONF    = 0.5
S_FACTOR     = 1.2
CONTROL_DT   = 1.0 / 500        # 500 Hz
G1_NUM_MOTOR = 29

# Arm joint indices (shoulder pitch/roll/yaw + elbow only)
#   Left:  15=shoulder_pitch, 16=shoulder_roll, 17=shoulder_yaw, 18=elbow
#   Right: 22=shoulder_pitch, 23=shoulder_roll, 24=shoulder_yaw, 25=elbow
ARM_INDICES = [15, 16, 17, 18, 22, 23, 24, 25]
ARM_NAMES   = [
    'L_sho_pitch', 'L_sho_roll', 'L_sho_yaw', 'L_elbow',
    'R_sho_pitch', 'R_sho_roll', 'R_sho_yaw', 'R_elbow',
]

EMA_ALPHA       = 0.1    # tracking smoothing — lower = smoother but more lag
REST_ALPHA      = 0.002  # drift-to-rest rate (500 Hz → ~1.4 s to halve error)
BIAS_THRESHOLD  = 0.5    # rad — max per-joint diff to auto-zero bias at startup
BIAS_FRAMES     = 10     # average this many inference frames before locking bias
STALE_THRESHOLD = 2.0    # seconds — treat stream as disconnected if frame older than this
MAX_JOINT_VEL   = 1.5    # rad/s — absolute max velocity per joint (safety clamp)
MAX_STEP        = MAX_JOINT_VEL * CONTROL_DT  # rad per 500Hz cycle (~0.003 rad)
INFER_COOLDOWN  = 0.02   # seconds — minimum gap between inferences to avoid GPU throttle

Kp = [
    60, 60, 60, 100, 40, 40,      # left leg
    60, 60, 60, 100, 40, 40,      # right leg
    60, 40, 40,                   # waist
    40, 40, 40, 40, 40, 40, 40,   # left arm
    40, 40, 40, 40, 40, 40, 40,   # right arm
]
Kd = [
    1, 1, 1, 2, 1, 1,
    1, 1, 1, 2, 1, 1,
    1, 1, 1,
    1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1,
]


class Mode:
    PR = 0
    AB = 1


# ── Gravity compensation ───────────────────────────────────────────────────────
_G       = 9.81
_M_UPPER = 1.0
_M_FORE  = 0.5
_R_UPPER = 0.15
_L_UPPER = 0.30
_R_FORE  = 0.13


def _gravity_tau(q: np.ndarray) -> np.ndarray:
    """
    Returns a (29,) feedforward torque array for arm gravity compensation.

    Shoulder pitch: tau = (m_upper*r_upper + m_fore*L_upper) * g * sin(q_pitch)
    Elbow:          tau = m_fore * r_fore * g * sin(q_pitch + q_elbow)
    """
    tau = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
    for sp, el in [(15, 18), (22, 25)]:
        qp = float(q[sp])
        qe = float(q[el])
        tau[sp] = (_M_UPPER * _R_UPPER + _M_FORE * _L_UPPER) * _G * np.sin(qp)
        tau[el] = _M_FORE * _R_FORE * _G * np.sin(qp + qe)
    return tau


def xyxy_to_cxcys(bbox):
    cx    = (bbox[0] + bbox[2]) / 2.0
    cy    = (bbox[1] + bbox[3]) / 2.0
    scale = max(bbox[2] - bbox[0], bbox[3] - bbox[1]) / 200.0 * S_FACTOR
    return cx, cy, scale


# ── Teleop class ──────────────────────────────────────────────────────────────

class RemoteTeleop:
    def __init__(self, network_iface: str, relay_url: str, countdown_secs: int,
                 no_robot: bool = False):
        self.network_iface  = network_iface
        self.relay_url      = relay_url
        self.countdown_secs = countdown_secs
        self.no_robot       = no_robot

        logger.info("Loading YOLO...")
        self.yolo = YOLO(os.path.join(_HERE, 'checkpoints', 'yolov8x.pt'))

        logger.info("Loading HMR2...")
        self.extractor = FeatureExtractor(DEVICE, flip_eval=False)

        logger.info("Loading retargeter...")
        self.retargeter = SMPLXToG1Retargeter(urdf_path=URDF_PATH, device='cpu')

        # Shared arm target (inference thread writes, robot/display thread reads)
        self._target_q        = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
        self._target_lock     = threading.Lock()
        self._inference_ready = False

        # Robot loop diagnostics
        self._robot_track_count = 0
        self._robot_rest_count  = 0
        self._robot_diag_time   = 0.0

        # Latest frame from WS receiver (always overwritten, never queued)
        self._latest_frame    = None   # numpy BGR or None
        self._frame_time      = 0.0    # time.monotonic() of last received frame
        self._frame_lock      = threading.Lock()
        self._ws_connected    = False
        self._ws_recv_fps     = 0.0

        # Pipeline timing (written by various threads, read by display)
        self._t_ws_decode_ms  = 0.0   # WS recv + JPEG decode
        self._t_yolo_ms       = 0.0   # YOLO detection
        self._t_hmr_ms        = 0.0   # HMR2 + retarget
        self._t_infer_total_ms = 0.0  # total inference
        self._t_frame_age_at_infer_ms = 0.0  # how old the frame was when inference started
        self._frames_drained  = 0

        if not no_robot:
            from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber, ChannelFactoryInitialize
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
            from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
            from unitree_sdk2py.utils.crc import CRC
            from unitree_sdk2py.utils.thread import RecurrentThread
            from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient
            self._ChannelFactoryInitialize = ChannelFactoryInitialize
            self._ChannelPublisher         = ChannelPublisher
            self._ChannelSubscriber        = ChannelSubscriber
            self._LowCmd_                  = LowCmd_
            self._LowState_                = LowState_
            self._RecurrentThread          = RecurrentThread
            self._MotionSwitcherClient     = MotionSwitcherClient
            self.low_cmd           = unitree_hg_msg_dds__LowCmd_()
            self.low_state         = None
            self.mode_machine_     = 0
            self.update_mode_machine_ = False
            self.crc               = CRC()
            self._cmd_q            = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
            self._cmd_q_ready      = False
            self._bias             = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
            self._bias_set         = False
            self._bias_accum       = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
            self._bias_count       = 0

        logger.info("All models loaded.")

    # ── Robot SDK ─────────────────────────────────────────────────────────────

    def _init_robot(self):
        self._ChannelFactoryInitialize(0, self.network_iface)

        msc = self._MotionSwitcherClient()
        msc.SetTimeout(5.0)
        msc.Init()
        status, result = msc.CheckMode()
        while result['name']:
            msc.ReleaseMode()
            status, result = msc.CheckMode()
            time.sleep(1)

        self.pub = self._ChannelPublisher("rt/lowcmd", self._LowCmd_)
        self.pub.Init()
        self.sub = self._ChannelSubscriber("rt/lowstate", self._LowState_)
        self.sub.Init(self._low_state_handler, 10)

        logger.info("Waiting for low state...")
        while not self.update_mode_machine_:
            time.sleep(0.1)
        logger.info("Robot ready.")

    def _low_state_handler(self, msg):
        self.low_state = msg
        if not self.update_mode_machine_:
            self.mode_machine_ = self.low_state.mode_machine
            self.update_mode_machine_ = True
        if not self._cmd_q_ready:
            for i in range(G1_NUM_MOTOR):
                self._cmd_q[i] = self.low_state.motor_state[i].q
            self._cmd_q_ready = True

    # ── 500 Hz robot loop ─────────────────────────────────────────────────────

    def _robot_loop(self):
        if self.low_state is None:
            return

        now = time.monotonic()
        frame_age = now - self._frame_time
        stream_live = self._inference_ready and frame_age < STALE_THRESHOLD

        if stream_live:
            self._robot_track_count += 1
            with self._target_lock:
                target = self._target_q.copy()
            if not self._bias_set:
                diff = np.abs(target[ARM_INDICES] - self._cmd_q[ARM_INDICES])
                if np.all(diff < BIAS_THRESHOLD):
                    for i in ARM_INDICES:
                        self._bias_accum[i] += target[i] - self._cmd_q[i]
                    self._bias_count += 1
                    if self._bias_count >= BIAS_FRAMES:
                        for i in ARM_INDICES:
                            self._bias[i] = self._bias_accum[i] / BIAS_FRAMES
                        logger.info("Startup bias set: " + str(self._bias[ARM_INDICES].round(3)))
                        self._bias_set = True
                else:
                    logger.info("Startup pose too far from rest — no bias applied.")
                    self._bias_set = True
            for i in ARM_INDICES:
                desired_i = (EMA_ALPHA * (target[i] - self._bias[i])
                             + (1.0 - EMA_ALPHA) * self._cmd_q[i])
                delta = desired_i - self._cmd_q[i]
                delta = max(-MAX_STEP, min(MAX_STEP, delta))
                self._cmd_q[i] += delta
        else:
            self._robot_rest_count += 1
            for i in ARM_INDICES:
                delta = -REST_ALPHA * self._cmd_q[i]
                delta = max(-MAX_STEP, min(MAX_STEP, delta))
                self._cmd_q[i] += delta

        if self._robot_diag_time == 0.0:
            self._robot_diag_time = now
        elif now - self._robot_diag_time >= 3.0:
            total = self._robot_track_count + self._robot_rest_count
            pct = (self._robot_track_count / total * 100) if total else 0
            logger.info(
                f"[ROBOT] tracking={pct:.0f}% ({self._robot_track_count}/{total}) | "
                f"frame_age={frame_age*1000:.0f}ms | "
                f"stale_thresh={STALE_THRESHOLD*1000:.0f}ms | "
                f"infer_ready={self._inference_ready}"
            )
            self._robot_track_count = 0
            self._robot_rest_count = 0
            self._robot_diag_time = now

        desired = self._cmd_q.copy()

        measured_q = np.array([self.low_state.motor_state[i].q
                                for i in range(G1_NUM_MOTOR)], dtype=np.float32)
        grav_tau = _gravity_tau(measured_q)

        self.low_cmd.mode_pr      = Mode.PR
        self.low_cmd.mode_machine = self.mode_machine_
        for i in range(G1_NUM_MOTOR):
            self.low_cmd.motor_cmd[i].mode = 1
            self.low_cmd.motor_cmd[i].q    = float(desired[i])
            self.low_cmd.motor_cmd[i].dq   = 0.0
            self.low_cmd.motor_cmd[i].tau  = float(grav_tau[i])
            self.low_cmd.motor_cmd[i].kp   = Kp[i]
            self.low_cmd.motor_cmd[i].kd   = Kd[i]

        self.low_cmd.crc = self.crc.Crc(self.low_cmd)
        self.pub.Write(self.low_cmd)

    # ── WebSocket frame receiver ──────────────────────────────────────────────

    def _ws_receiver_thread(self):
        """Runs in a daemon thread; manages its own asyncio event loop."""
        asyncio.run(self._ws_receiver_loop())

    async def _ws_receiver_loop(self):
        url = self.relay_url.rstrip("/")
        if "?" not in url:
            url += "?role=consumer"
        elif "role=" not in url:
            url += "&role=consumer"

        while True:
            try:
                logger.info(f"Connecting to relay: {url}")
                async with websockets.connect(url, max_size=10 * 1024 * 1024) as ws:
                    self._ws_connected = True
                    logger.info("Relay connected — receiving frames")

                    stat_frames = 0
                    stat_time = time.monotonic()

                    async for message in ws:
                        if not isinstance(message, bytes):
                            continue

                        t0 = time.monotonic()
                        buf = np.frombuffer(message, dtype=np.uint8)
                        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                        if frame is None:
                            continue

                        now = time.monotonic()
                        self._t_ws_decode_ms = (now - t0) * 1000.0
                        self._frames_drained = 0

                        with self._frame_lock:
                            self._latest_frame = frame
                            self._frame_time = now

                        stat_frames += 1
                        elapsed = now - stat_time
                        if elapsed >= 2.0:
                            self._ws_recv_fps = stat_frames / elapsed
                            stat_frames = 0
                            stat_time = now

            except (websockets.ConnectionClosed, OSError) as e:
                logger.warning(f"Relay disconnected: {e}")
            except Exception as e:
                logger.warning(f"WS receiver error: {e}")
            finally:
                self._ws_connected = False

            logger.info("Reconnecting in 2s...")
            await asyncio.sleep(2.0)

    # ── Inference ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _run_inference(self, frame_bgr, frame_born: float):
        t_start = time.monotonic()
        self._t_frame_age_at_infer_ms = (t_start - frame_born) * 1000.0

        t0 = time.monotonic()
        results = self.yolo.predict(
            frame_bgr, device=DEVICE, classes=0,
            conf=BBOX_CONF, save=False, verbose=False
        )
        bboxes = results[0].boxes.xyxy.cpu().numpy()
        self._t_yolo_ms = (time.monotonic() - t0) * 1000.0

        if len(bboxes) == 0:
            return

        areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
        bbox  = bboxes[np.argmax(areas)]

        cx, cy, scale = xyxy_to_cxcys(bbox)
        if scale <= 0:
            return

        t1 = time.monotonic()
        img_rgb     = frame_bgr[..., ::-1].copy()
        norm_img, _ = process_image(img_rgb, [cx, cy], scale, 256, 256)
        norm_t      = torch.from_numpy(norm_img).unsqueeze(0).to(DEVICE)

        _go, body_pose, _betas, _cam = self.extractor.model(norm_t, encode=False)
        body_rotmats = body_pose[:, :21, :, :].cpu()
        q_body, _, _ = self.retargeter._retarget_body(body_rotmats)
        self._t_hmr_ms = (time.monotonic() - t1) * 1000.0

        new_q = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
        for i in ARM_INDICES:
            new_q[i] = float(q_body[0, i])

        with self._target_lock:
            self._target_q[:] = new_q
            self._inference_ready = True

        self._t_infer_total_ms = (time.monotonic() - t_start) * 1000.0

    def _inference_loop(self, frame_q):
        infer_count = 0
        last_log = time.monotonic()
        last_infer = 0.0
        while True:
            try:
                frame, frame_born = frame_q.get(timeout=1.0)
            except Exception:
                continue
            if frame is None:
                break

            # Cooldown between inferences to prevent GPU thermal throttling
            since_last = time.monotonic() - last_infer
            if since_last < INFER_COOLDOWN:
                time.sleep(INFER_COOLDOWN - since_last)

            try:
                self._run_inference(frame, frame_born)
                last_infer = time.monotonic()
                infer_count += 1
                now = time.monotonic()
                if now - last_log >= 3.0:
                    logger.info(
                        f"[DIAG] infer_fps={infer_count / (now - last_log):.1f} | "
                        f"yolo={self._t_yolo_ms:.0f}ms | "
                        f"hmr={self._t_hmr_ms:.0f}ms | "
                        f"total={self._t_infer_total_ms:.0f}ms | "
                        f"age@infer={self._t_frame_age_at_infer_ms:.0f}ms"
                    )
                    infer_count = 0
                    last_log = now
            except Exception as e:
                logger.warning(f"Inference error: {e}")

    # ── Display overlays ──────────────────────────────────────────────────────

    @staticmethod
    def _draw_countdown(frame, secs_remaining: float):
        out  = frame.copy()
        h, w = out.shape[:2]
        mins = int(secs_remaining) // 60
        secs = int(secs_remaining) % 60
        text = f"Starting in  {mins:02d}:{secs:02d}"
        font, scale, thick = cv2.FONT_HERSHEY_DUPLEX, 2.0, 3
        (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
        x, y = (w - tw) // 2, (h + th) // 2
        cv2.putText(out, text, (x + 3, y + 3), font, scale, (0, 0, 0), thick + 2)
        cv2.putText(out, text, (x, y),         font, scale, (0, 255, 80), thick)
        return out

    def _draw_live(self, frame, frame_age_ms: float):
        out = frame.copy()
        h, w = out.shape[:2]

        cv2.putText(out, "REMOTE", (20, 50),
                    cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 0, 255), 3)

        # Pipeline timing (top-right)
        age_color = (0, 255, 0) if frame_age_ms < 100 else (0, 200, 255) if frame_age_ms < 300 else (0, 0, 255)
        stats = [
            f"Frame age:    {frame_age_ms:.0f} ms",
            f"Recv FPS:     {self._ws_recv_fps:.1f}",
            f"WS+Decode:    {self._t_ws_decode_ms:.0f} ms",
            f"YOLO:         {self._t_yolo_ms:.0f} ms",
            f"HMR2+Retarg:  {self._t_hmr_ms:.0f} ms",
            f"Infer total:  {self._t_infer_total_ms:.0f} ms",
            f"Age@infer:    {self._t_frame_age_at_infer_ms:.0f} ms",
            f"Drained:      {self._frames_drained}",
            f"Relay:        {'ON' if self._ws_connected else 'OFF'}",
        ]
        for k, txt in enumerate(stats):
            if k == 0:
                color = age_color
            elif k in (3, 4, 5):
                color = (0, 200, 255) if self._t_infer_total_ms > 100 else (0, 255, 0)
            else:
                color = (200, 200, 200)
            cv2.putText(out, txt, (w - 320, 30 + k * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)

        if self._inference_ready:
            with self._target_lock:
                q = self._target_q.copy()
            for k, i in enumerate(ARM_INDICES):
                label = f"{ARM_NAMES[k]}: {np.degrees(q[i]):+.1f} deg"
                cv2.putText(out, label, (20, 100 + k * 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 200), 2)
        return out

    # ── Main ──────────────────────────────────────────────────────────────────

    def run(self):
        if not self.no_robot:
            self._init_robot()
            ctrl_thread = self._RecurrentThread(
                interval=CONTROL_DT, target=self._robot_loop, name="robot_ctrl"
            )
            while not self._cmd_q_ready:
                time.sleep(0.05)
            ctrl_thread.Start()
            logger.info("Robot control started.")

        # Start WS receiver in background
        ws_thread = threading.Thread(target=self._ws_receiver_thread, daemon=True)
        ws_thread.start()

        logger.info("Waiting for first frame from relay...")
        while self._latest_frame is None:
            time.sleep(0.1)

        with self._frame_lock:
            h, w = self._latest_frame.shape[:2]
        logger.info(f"Stream {w}x{h}")

        frame_q = queue.Queue(maxsize=1)
        infer_thread = threading.Thread(
            target=self._inference_loop, args=(frame_q,), daemon=True
        )
        infer_thread.start()

        countdown_end = time.time() + self.countdown_secs
        logger.info(f"Countdown: {self.countdown_secs} s")

        DISPLAY_INTERVAL = 1.0 / 30  # cap display loop at ~30fps like cap.read()
        last_display_time = 0.0
        prev_frame_time = 0.0

        while True:
            now_mono = time.monotonic()

            # Rate-limit to ~30fps to match original cap.read() pacing
            elapsed_since_display = now_mono - last_display_time
            if elapsed_since_display < DISPLAY_INTERVAL:
                time.sleep(DISPLAY_INTERVAL - elapsed_since_display)
                now_mono = time.monotonic()

            with self._frame_lock:
                frame = self._latest_frame
                frame_time = self._frame_time

            if frame is None:
                time.sleep(0.01)
                continue

            frame_age = now_mono - frame_time
            frame_age_ms = frame_age * 1000.0

            now       = time.time()
            remaining = countdown_end - now
            live      = remaining <= 0

            if live:
                # Only feed inference with genuinely new frames
                new_frame = frame_time != prev_frame_time
                prev_frame_time = frame_time
                if new_frame and frame_age < STALE_THRESHOLD:
                    if frame_q.full():
                        try:
                            frame_q.get_nowait()
                        except Exception:
                            pass
                    try:
                        frame_q.put_nowait((frame.copy(), frame_time))
                    except Exception:
                        pass
                display = self._draw_live(frame, frame_age_ms)
            else:
                display = self._draw_countdown(frame, remaining)

            cv2.imshow('G1 Remote Teleop  (q to quit)', display)
            last_display_time = time.monotonic()
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_q.put((None, 0))
        infer_thread.join(timeout=3)
        cv2.destroyAllWindows()
        logger.info("Done.")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Remote G1 arm teleoperation via WebSocket relay')
    parser.add_argument('network_iface', type=str, nargs='?', default=None,
                        help='Network interface connected to robot (e.g. eno1). '
                             'Not required with --no-robot.')
    parser.add_argument('--relay',     type=str, default='ws://localhost:8765',
                        help='WebSocket relay URL (default: ws://localhost:8765)')
    parser.add_argument('--countdown', type=int, default=30,
                        help='Seconds before robot starts following (default: 30)')
    parser.add_argument('--no-robot',  action='store_true',
                        help='Run pose estimation only, no robot connection')
    args = parser.parse_args()

    if not args.no_robot and args.network_iface is None:
        parser.error("network_iface is required unless --no-robot is set")

    if args.no_robot:
        print(f"\nPreview mode (no robot)  |  Relay: {args.relay}")
    else:
        print(f"\nNetwork: {args.network_iface}  |  Relay: {args.relay}  |  Countdown: {args.countdown}s")
        print("WARNING: Robot arms will move after the countdown.")
    input("Press Enter to load models...\n")

    teleop = RemoteTeleop(
        network_iface  = args.network_iface,
        relay_url      = args.relay,
        countdown_secs = args.countdown,
        no_robot       = args.no_robot,
    )
    teleop.run()


if __name__ == '__main__':
    main()
