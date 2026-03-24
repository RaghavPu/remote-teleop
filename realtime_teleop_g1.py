#!/usr/bin/env python3
"""
Real-time G1 arm teleoperation via HMR2 body pose estimation.

Pipeline:
  Camera → YOLO → HMR2 → SMPL body_pose (rotation matrices, B×23×3×3)
  → first 21 joints → SMPLXToG1Retargeter._retarget_body()
  → G1 shoulder + elbow joints (indices 15-18 left, 22-25 right)
  → Unitree G1 low-level control at 500 Hz

Run from the teleop directory:
  conda activate teleop
  python realtime_teleop_g1.py eno1
  python realtime_teleop_g1.py eno1 --camera 2 --countdown 600

Preview mode (no robot needed — shows estimated joint angles on screen):
  python realtime_teleop_g1.py --no-robot
  python realtime_teleop_g1.py --no-robot --camera 2
"""

import os
import argparse
import time
import threading
import queue

import cv2
import numpy as np
import torch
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
# Quasi-static feedforward torque for shoulder pitch and elbow joints.
# Based on approximate G1 arm geometry; tune _M_UPPER/_M_FORE if needed.
_G       = 9.81   # m/s²
_M_UPPER = 1.0    # kg  — upper arm mass
_M_FORE  = 0.5    # kg  — forearm mass
_R_UPPER = 0.15   # m   — upper arm COM distance from shoulder joint
_L_UPPER = 0.30   # m   — upper arm length (shoulder → elbow)
_R_FORE  = 0.13   # m   — forearm COM distance from elbow joint


def _gravity_tau(q: np.ndarray) -> np.ndarray:
    """
    Returns a (29,) feedforward torque array for arm gravity compensation.

    Shoulder pitch: tau = (m_upper*r_upper + m_fore*L_upper) * g * sin(q_pitch)
    Elbow:          tau = m_fore * r_fore * g * sin(q_pitch + q_elbow)

    Shoulder roll/yaw and wrist joints get zero (gravity effect is small
    compared to the pitch/elbow axes).
    """
    tau = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
    for sp, el in [(15, 18), (22, 25)]:   # (left), (right)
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

class RealtimeTeleop:
    def __init__(self, network_iface: str, camera_id: int, countdown_secs: int,
                 no_robot: bool = False):
        self.network_iface  = network_iface
        self.camera_id      = camera_id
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

        if self._inference_ready:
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
                self._cmd_q[i] = (EMA_ALPHA * (target[i] - self._bias[i])
                                  + (1.0 - EMA_ALPHA) * self._cmd_q[i])
        else:
            # Smoothly drift arm joints back to rest (zero)
            for i in ARM_INDICES:
                self._cmd_q[i] = (1.0 - REST_ALPHA) * self._cmd_q[i]
        desired = self._cmd_q.copy()

        # Gravity compensation based on current measured joint positions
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

    # ── Inference ─────────────────────────────────────────────────────────────

    @torch.no_grad()
    def _run_inference(self, frame_bgr):
        results = self.yolo.predict(
            frame_bgr, device=DEVICE, classes=0,
            conf=BBOX_CONF, save=False, verbose=False
        )
        bboxes = results[0].boxes.xyxy.cpu().numpy()
        if len(bboxes) == 0:
            return

        areas = (bboxes[:, 2] - bboxes[:, 0]) * (bboxes[:, 3] - bboxes[:, 1])
        bbox  = bboxes[np.argmax(areas)]

        cx, cy, scale = xyxy_to_cxcys(bbox)
        if scale <= 0:
            return

        img_rgb     = frame_bgr[..., ::-1].copy()
        norm_img, _ = process_image(img_rgb, [cx, cy], scale, 256, 256)
        norm_t      = torch.from_numpy(norm_img).unsqueeze(0).to(DEVICE)

        _go, body_pose, _betas, _cam = self.extractor.model(norm_t, encode=False)
        body_rotmats = body_pose[:, :21, :, :].cpu()
        q_body, _, _ = self.retargeter._retarget_body(body_rotmats)

        new_q = np.zeros(G1_NUM_MOTOR, dtype=np.float32)
        for i in ARM_INDICES:
            new_q[i] = float(q_body[0, i])

        with self._target_lock:
            self._target_q[:] = new_q
            self._inference_ready = True

    def _inference_loop(self, frame_q):
        while True:
            try:
                frame = frame_q.get(timeout=1.0)
            except Exception:
                continue
            if frame is None:
                break
            try:
                self._run_inference(frame)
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

    def _draw_live(self, frame):
        out = frame.copy()
        cv2.putText(out, "LIVE", (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1.5, (0, 0, 255), 3)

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

        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            logger.error(f"Cannot open camera {self.camera_id}")
            return

        W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(f"Camera {W}×{H}")

        frame_q = queue.Queue(maxsize=1)
        infer_thread = threading.Thread(
            target=self._inference_loop, args=(frame_q,), daemon=True
        )
        infer_thread.start()

        countdown_end = time.time() + self.countdown_secs
        logger.info(f"Countdown: {self.countdown_secs} s")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            now       = time.time()
            remaining = countdown_end - now
            live      = remaining <= 0

            if live:
                if frame_q.full():
                    try:
                        frame_q.get_nowait()
                    except Exception:
                        pass
                try:
                    frame_q.put_nowait(frame.copy())
                except Exception:
                    pass
                display = self._draw_live(frame)
            else:
                display = self._draw_countdown(frame, remaining)

            cv2.imshow('G1 Realtime Teleop  (q to quit)', display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        frame_q.put(None)
        infer_thread.join(timeout=3)
        cap.release()
        cv2.destroyAllWindows()
        logger.info("Done.")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Real-time G1 arm teleoperation')
    parser.add_argument('network_iface', type=str, nargs='?', default=None,
                        help='Network interface connected to robot (e.g. eno1). '
                             'Not required with --no-robot.')
    parser.add_argument('--camera',    type=int, default=0,
                        help='Camera device ID (default: 0)')
    parser.add_argument('--countdown', type=int, default=30,
                        help='Seconds before robot starts following (default: 30)')
    parser.add_argument('--no-robot',  action='store_true',
                        help='Run pose estimation only, no robot connection')
    args = parser.parse_args()

    if not args.no_robot and args.network_iface is None:
        parser.error("network_iface is required unless --no-robot is set")

    if args.no_robot:
        print(f"\nPreview mode (no robot)  |  Camera: {args.camera}")
    else:
        print(f"\nNetwork: {args.network_iface}  |  Camera: {args.camera}  |  Countdown: {args.countdown}s")
        print("WARNING: Robot arms will move after the countdown.")
    input("Press Enter to load models...\n")

    teleop = RealtimeTeleop(
        network_iface  = args.network_iface,
        camera_id      = args.camera,
        countdown_secs = args.countdown,
        no_robot       = args.no_robot,
    )
    teleop.run()


if __name__ == '__main__':
    main()
