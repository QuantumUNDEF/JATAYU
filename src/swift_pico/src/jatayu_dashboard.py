#!/usr/bin/env python3
"""JATAYU Human-in-the-Loop Aerial First Response Web Dashboard."""

import base64
import json
import os
import threading
import time
import urllib.error
import urllib.request
from flask import Flask, Response, jsonify, render_template_string, request

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from error_msg.msg import Error
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Header, String
from swift_msgs.msg import SwiftMsgs
from whycode_interfaces.msg import MarkerArray


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>JATAYU — Aerial First Response Console</title>
  <style>
    :root {
      --bg: #0b0f14;
      --card: #121821;
      --border: #1f2937;
      --green: #22c55e;
      --green-dim: rgba(34, 197, 94, 0.14);
      --red: #ef4444;
      --amber: #f59e0b;
      --text: #f3f4f6;
      --muted: #9ca3af;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: Inter, system-ui, -apple-system, sans-serif; }
    body { background: var(--bg); color: var(--text); padding: 18px; }
    .header {
      display: flex; justify-content: space-between; align-items: center;
      border-bottom: 1px solid var(--border); padding-bottom: 14px; margin-bottom: 16px;
    }
    .brand h1 { font-size: 22px; letter-spacing: 1px; color: var(--green); }
    .brand p { font-size: 12px; color: var(--muted); margin-top: 2px; }
    .badge {
      padding: 6px 12px; border-radius: 999px; font-size: 12px; font-weight: 600;
      background: var(--green-dim); color: var(--green); border: 1px solid rgba(34,197,94,0.35);
    }
    .badge.offline { background: rgba(239,68,68,0.14); color: var(--red); border-color: rgba(239,68,68,0.35); }
    .pipeline {
      display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-bottom: 16px;
    }
    .stage {
      background: var(--card); border: 1px solid var(--border); border-radius: 8px;
      padding: 10px; text-align: center; font-size: 12px; font-weight: 600; color: var(--muted);
    }
    .stage.active {
      border-color: var(--green); background: var(--green-dim); color: var(--green);
    }
    .grid { display: grid; grid-template-columns: 1.35fr 1fr; gap: 16px; }
    .card {
      background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px;
    }
    .card h2 { font-size: 14px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); margin-bottom: 12px; }
    .video-wrap {
      position: relative; background: #000; border-radius: 8px; overflow: hidden;
      border: 1px solid var(--border); aspect-ratio: 1 / 1; max-height: 620px; width: 100%;
    }
    .video-wrap img { width: 100%; height: 100%; object-fit: contain; display: block; }
    .controls { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 16px; }
    button {
      border: none; border-radius: 8px; padding: 12px 14px; font-size: 13px; font-weight: 700;
      cursor: pointer; transition: opacity 0.15s;
    }
    button:hover { opacity: 0.9; }
    .btn-auth { background: var(--green); color: #052e16; }
    .btn-abort { background: var(--red); color: #fff; }
    .btn-hover { background: #1f2937; color: var(--text); border: 1px solid #374151; }
    .btn-hover.active { background: var(--amber); color: #1f1300; border-color: var(--amber); }
    .btn-rth { background: #2563eb; color: #fff; }
    .metrics { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 16px; }
    .metric {
      background: #0d131b; border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;
    }
    .metric .label { font-size: 11px; color: var(--muted); text-transform: uppercase; }
    .metric .val { font-size: 17px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
    .report-box {
      background: #0d131b; border: 1px solid var(--border); border-radius: 8px;
      padding: 12px; font-size: 12px; line-height: 1.55; max-height: 240px; overflow-y: auto;
      white-space: pre-wrap; color: #d1d5db;
    }
    .row-space { display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px; }
    .btn-dl { background: #1f2937; color: var(--text); padding: 6px 10px; font-size: 11px; }
    .btn-cap { background: #0f766e; color: #ecfeff; padding: 6px 10px; font-size: 11px; margin-right: 6px; }
    .snap-list { display: flex; flex-direction: column; gap: 10px; margin-top: 12px; max-height: 300px; overflow-y: auto; }
    .snap-card {
      display: grid; grid-template-columns: 96px 1fr; gap: 10px;
      background: #0d131b; border: 1px solid var(--border); border-radius: 8px; padding: 10px;
    }
    .snap-card img { width: 96px; height: 96px; object-fit: cover; border-radius: 6px; border: 1px solid #374151; }
    .snap-meta { font-size: 12px; line-height: 1.45; }
    .tag { display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 10px; font-weight: 700; margin-right: 6px; }
    .tag-crit { background: rgba(239,68,68,0.2); color: #fca5a5; }
    .tag-stab { background: rgba(245,158,11,0.2); color: #fcd34d; }
    .tag-rec { background: rgba(34,197,94,0.2); color: #86efac; }
    @media (max-width: 960px) { .grid { grid-template-columns: 1fr; } .pipeline { grid-template-columns: repeat(3, 1fr); } }
  </style>
</head>
<body>
  <div class="header">
    <div class="brand">
      <h1>JATAYU // FIRST RESPONSE CONSOLE</h1>
      <p>Team FirstFlight &bull; Human-in-the-Loop Aerial Situational Awareness</p>
    </div>
    <div style="display:flex;gap:8px;align-items:center;">
      <button class="btn-dl" onclick="setApiKey()" id="ai-badge" title="Configure Gemini Vision API Key">AI: CHECKING</button>
      <div id="conn-badge" class="badge offline">CONTROLLER: CONNECTING</div>
    </div>
  </div>

  <div class="pipeline" id="pipeline">
    <div class="stage" data-stage="ALERT">1. ALERT</div>
    <div class="stage" data-stage="AUTHORIZATION">2. AUTHORIZATION</div>
    <div class="stage" data-stage="DISPATCH">3. DISPATCH</div>
    <div class="stage" data-stage="NAVIGATE">4. NAVIGATE</div>
    <div class="stage" data-stage="OBSERVE">5. OBSERVE</div>
    <div class="stage" data-stage="REPORT">6. REPORT</div>
  </div>

  <div class="grid">
    <div class="card">
      <h2>Live Overhead Aerial Feed</h2>
      <div class="video-wrap">
        <img src="/video_feed" alt="Live Drone Overhead Feed" />
      </div>
    </div>

    <div>
      <div class="card" style="margin-bottom: 16px;">
        <h2>Operator Control (Human-in-the-Loop)</h2>
        <div class="controls">
          <button class="btn-auth" onclick="sendCmd('authorize')">AUTHORIZE &amp; DISPATCH</button>
          <button class="btn-abort" onclick="sendCmd('abort')">EMERGENCY ABORT</button>
          <button id="btn-hover" class="btn-hover" onclick="toggleHover()">HOVER HOLD</button>
          <button class="btn-rth" onclick="sendCmd('rth')">RTH &amp; EXIT</button>
        </div>
        <div class="metrics">
          <div class="metric"><div class="label">Drone Position (X, Y, Z)</div><div class="val" id="pos">--</div></div>
          <div class="metric"><div class="label">Position Error (m)</div><div class="val" id="err">--</div></div>
          <div class="metric"><div class="label">Active Target</div><div class="val" id="target">STANDBY</div></div>
          <div class="metric"><div class="label">Mission Elapsed</div><div class="val" id="elapsed">0.0 s</div></div>
          <div class="metric"><div class="label">Geofence Status</div><div class="val" id="geofence" style="color: var(--green);">SAFE</div></div>
          <div class="metric"><div class="label">RC (R / P / T / Y)</div><div class="val" id="rc">--</div></div>
        </div>
      </div>

      <div class="card">
        <div class="row-space">
          <h2 style="margin-bottom: 0;">AI Incident Intelligence &amp; Snapshots</h2>
          <div>
            <button class="btn-cap" onclick="captureSnapshot()">Capture Snapshot</button>
            <button class="btn-dl" onclick="downloadReport()">Download JSON</button>
          </div>
        </div>
        <div class="report-box" id="report">Waiting for mission telemetry...</div>
        <div class="snap-list" id="snap-list"></div>
      </div>
    </div>
  </div>

  <script>
    let latestState = {};
    async function sendCmd(action) {
      await fetch('/api/command/' + action, { method: 'POST' });
    }
    async function toggleHover() {
      const action = latestState.hover_hold ? 'hover_off' : 'hover_on';
      await sendCmd(action);
    }
    async function captureSnapshot() {
      await fetch('/api/snapshot', { method: 'POST' });
    }
    async function setApiKey() {
      const key = prompt('Enter Gemini API Key (leave blank to keep Local CV fallback):', '');
      if (key === null) return;
      await fetch('/api/config', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ gemini_api_key: key.trim() })
      });
    }
    let lastSnapSig = '';
    function downloadReport() {
      const blob = new Blob([JSON.stringify(latestState, null, 2)], { type: 'application/json' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'jatayu_incident_report.json';
      a.click();
    }
    async function poll() {
      try {
        const res = await fetch('/api/telemetry');
        const d = await res.json();
        latestState = d;
        const badge = document.getElementById('conn-badge');
        badge.textContent = d.controller_online ? 'CONTROLLER: ONLINE' : 'CONTROLLER: OFFLINE';
        badge.className = 'badge' + (d.controller_online ? '' : ' offline');

        const aiBadge = document.getElementById('ai-badge');
        aiBadge.textContent = d.gemini_enabled ? 'AI: GEMINI 2.5 FLASH' : 'AI: LOCAL CV (SET KEY)';
        aiBadge.style.color = d.gemini_enabled ? 'var(--green)' : 'var(--amber)';
        aiBadge.style.border = d.gemini_enabled ? '1px solid rgba(34,197,94,0.35)' : '1px solid rgba(245,158,11,0.35)';

        document.getElementById('pos').textContent = `${d.pos[0].toFixed(2)}, ${d.pos[1].toFixed(2)}, ${d.pos[2].toFixed(2)}`;
        const errNorm = Math.hypot(d.err[0], d.err[1], d.err[2]);
        document.getElementById('err').textContent = `${errNorm.toFixed(2)} m`;
        document.getElementById('target').textContent = d.active_target || 'STANDBY';
        document.getElementById('elapsed').textContent = `${d.elapsed_sec.toFixed(1)} s`;
        const gf = document.getElementById('geofence');
        gf.textContent = d.geofence_ok ? 'SAFE (IN-BOUNDS)' : 'BREACH DETECTED';
        gf.style.color = d.geofence_ok ? 'var(--green)' : 'var(--red)';
        document.getElementById('rc').textContent = `${d.rc[0]} / ${d.rc[1]} / ${d.rc[2]} / ${d.rc[3]}`;

        const hoverBtn = document.getElementById('btn-hover');
        hoverBtn.classList.toggle('active', !!d.hover_hold);
        hoverBtn.textContent = d.hover_hold ? 'RESUME MISSION (HOVERING)' : 'HOVER HOLD';

        document.querySelectorAll('.stage').forEach(el => {
          el.classList.toggle('active', el.dataset.stage === d.stage);
        });

        const lines = [
          `MISSION STAGE   : ${d.stage}`,
          `ACTIVE TARGET   : ${d.active_target || 'None'}`,
          `TARGETS VISITED : ${d.visited.length ? d.visited.join(', ') : 'None yet'}`,
          `GEOFENCE CHECK  : ${d.geofence_ok ? 'PASS (0 breaches)' : 'ALERT: Out of bounds'}`,
          `ELAPSED TIME    : ${d.elapsed_sec.toFixed(1)} s`,
          `STATUS          : ${d.aborted ? 'ABORTED BY OPERATOR' : (d.stage === 'REPORT' ? 'MISSION COMPLETE' : 'ACTIVE')}`
        ];
        document.getElementById('report').textContent = lines.join('\\n');

        const snapWrap = document.getElementById('snap-list');
        const incidents = d.incidents || [];
        const sig = incidents.map(i => `${i.id}|${i.priority}|${i.hazard}|${i.ai_engine}|${i.brief}`).join(';;');
        if (sig !== lastSnapSig) {
          lastSnapSig = sig;
          snapWrap.innerHTML = incidents.slice().reverse().map(inc => {
            const cls = inc.priority === 'CRITICAL' ? 'tag-crit' : (inc.priority === 'STABLE' ? 'tag-stab' : 'tag-rec');
            return `<div class="snap-card">
              <img src="data:image/jpeg;base64,${inc.image_b64}" alt="Snapshot" />
              <div class="snap-meta">
                <div><span class="tag ${cls}">${inc.priority}</span><strong>${inc.target}</strong> &bull; Hazard: ${inc.hazard} &bull; <span style="color:var(--green);font-size:11px;">${inc.ai_engine || 'Local CV'}</span></div>
                <div style="color:#d1d5db;margin-top:4px;">${inc.brief}</div>
              </div>
            </div>`;
          }).join('');
        }
      } catch (e) {}
    }
    setInterval(poll, 250);
    poll();
  </script>
</body>
</html>
"""


class JatayuDashboardNode(Node):
    """ROS 2 bridge backing the Jatayu operator web dashboard."""

    def __init__(self):
        super().__init__("jatayu_dashboard")
        self.bridge = CvBridge()
        self.lock = threading.Lock()
        self.latest_jpeg = None
        self.latest_frame = None
        self.latest_uv = (640, 640)
        self.last_heartbeat = 0.0
        self.mission_start = None
        self.captured_targets = set()
        self.incidents = []
        self.declare_parameter("gemini_api_key", "")
        self.key_file = os.path.expanduser("~/.config/jatayu_gemini_key")
        param_key = str(self.get_parameter("gemini_api_key").value or "").strip()
        file_key = ""
        if os.path.exists(self.key_file):
            try:
                with open(self.key_file, "r", encoding="utf-8") as kf:
                    file_key = kf.read().strip()
            except Exception:
                pass
        self.gemini_api_key = (
            param_key
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
            or file_key
        )
        self.gemini_model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash"
        self.state = {
            "pos": [0.0, 0.0, 0.0],
            "err": [0.0, 0.0, 0.0],
            "rc": [1500, 1500, 1500, 1500],
            "stage": "ALERT",
            "active_target": "STANDBY",
            "visited": [],
            "geofence_ok": True,
            "aborted": False,
            "hover_hold": False,
        }

        self.op_pub = self.create_publisher(String, "/operator_command", 10)
        self.create_subscription(Image, "/whycode_node/image_out", self._img_cb, 1)
        self.create_subscription(MarkerArray, "/whycode_node/markers", self._marker_cb, 1)
        self.create_subscription(Error, "/pos_error", self._err_cb, 1)
        self.create_subscription(SwiftMsgs, "/drone_command", self._rc_cb, 1)
        self.create_subscription(Header, "/controller_heartbeat", self._hb_cb, 1)
        self.create_subscription(String, "/mission_status", self._status_cb, 10)

    def _img_cb(self, msg):
        try:
            frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with self.lock:
                    self.latest_frame = frame
                    self.latest_jpeg = buf.tobytes()
        except Exception:
            pass

    def _marker_cb(self, msg):
        marker = next((m for m in msg.markers if m.id == 2), None)
        if marker is None:
            return
        p = marker.position.position
        in_bounds = abs(p.x) <= 6.8 and abs(p.y) <= 6.8 and 10.0 <= p.z <= 16.0
        with self.lock:
            self.state["pos"] = [float(p.x), float(p.y), float(p.z)]
            self.latest_uv = (int(marker.u), int(marker.v))
            self.state["geofence_ok"] = in_bounds

    def _err_cb(self, msg):
        with self.lock:
            self.state["err"] = [float(msg.pitch_error), float(msg.roll_error), float(msg.throttle_error)]

    def _rc_cb(self, msg):
        with self.lock:
            self.state["rc"] = [int(msg.rc_roll), int(msg.rc_pitch), int(msg.rc_throttle), int(msg.rc_yaw)]

    def _hb_cb(self, _msg):
        with self.lock:
            self.last_heartbeat = time.monotonic()

    def _status_cb(self, msg):
        try:
            payload = json.loads(msg.data)
            with self.lock:
                for key in ("stage", "active_target", "visited", "aborted"):
                    if key in payload:
                        self.state[key] = payload[key]
                if self.mission_start is None and payload.get("stage") in ("DISPATCH", "NAVIGATE"):
                    self.mission_start = time.monotonic()
            if payload.get("stage") == "OBSERVE":
                target = payload.get("active_target", "")
                if target and target not in self.captured_targets:
                    self.captured_targets.add(target)
                    self.capture_incident_snapshot(target)
        except Exception:
            pass

    def capture_incident_snapshot(self, target_label=None):
        with self.lock:
            frame = None if self.latest_frame is None else self.latest_frame.copy()
            u, v = self.latest_uv
            pos = list(self.state["pos"])
            label = target_label or self.state.get("active_target", "MANUAL_RECON")
            elapsed = (time.monotonic() - self.mission_start) if self.mission_start else 0.0

        if frame is None:
            frame = np.zeros((480, 480, 3), dtype=np.uint8)
            u, v = 240, 240

        h, w = frame.shape[:2]
        half = 140
        x1, x2 = max(0, u - half), min(w, u + half)
        y1, y2 = max(0, v - half), min(h, v + half)
        crop = frame[y1:y2, x1:x2].copy()
        if crop.size == 0:
            crop = frame.copy()

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        dark_mask = cv2.inRange(hsv, np.array([0, 0, 0]), np.array([179, 110, 85]))
        ch, cw = dark_mask.shape[:2]
        sectors = {
            "North": float(np.mean(dark_mask[:ch // 2, :] > 0)),
            "South": float(np.mean(dark_mask[ch // 2:, :] > 0)),
            "West": float(np.mean(dark_mask[:, :cw // 2] > 0)),
            "East": float(np.mean(dark_mask[:, cw // 2:] > 0)),
        }
        blocked = [k for k, density in sectors.items() if density > 0.22]
        clear = [k for k in sectors if k not in blocked]
        avg_density = sum(sectors.values()) / 4.0
        hazard = "HIGH" if avg_density > 0.28 else ("MODERATE" if avg_density > 0.14 else "LOW")

        if "critical" in label.lower():
            priority = "CRITICAL"
        elif "stable" in label.lower():
            priority = "STABLE"
        else:
            red_px = np.sum(cv2.inRange(hsv, np.array([0, 100, 80]), np.array([10, 255, 255])) > 0)
            yellow_px = np.sum(cv2.inRange(hsv, np.array([18, 80, 80]), np.array([42, 255, 255])) > 0)
            priority = "CRITICAL" if red_px > 60 else ("STABLE" if yellow_px > 60 else "RECON")

        approach_str = ", ".join(clear) if clear else "Aerial drop / caution all sides"
        blocked_str = ", ".join(blocked) if blocked else "None"
        brief = (
            f"Coords ({pos[0]:.2f}, {pos[1]:.2f}) @ {elapsed:.1f}s. "
            f"Blocked sectors: {blocked_str}. Recommended ground approach: {approach_str}."
        )

        # Draw tactical reticle on snapshot
        cv2.drawMarker(crop, (crop.shape[1] // 2, crop.shape[0] // 2), (34, 197, 94), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(crop, f"{priority}: {label}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (34, 197, 94), 2)
        ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 82])
        img_b64 = base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""

        record = {
            "id": len(self.incidents) + 1,
            "target": label,
            "priority": priority,
            "hazard": hazard,
            "blocked_sectors": blocked,
            "clear_sectors": clear,
            "pos": [round(pos[0], 2), round(pos[1], 2), round(pos[2], 2)],
            "elapsed_sec": round(elapsed, 1),
            "ai_engine": "Gemini Vision (analyzing...)" if self.gemini_api_key else "Local CV",
            "brief": brief,
            "image_b64": img_b64,
        }
        with self.lock:
            record["id"] = len(self.incidents) + 1
            self.incidents.append(record)
            api_key = self.gemini_api_key
            model = self.gemini_model

        if api_key and img_b64:
            threading.Thread(
                target=self._enrich_with_gemini,
                args=(record["id"], img_b64, label, pos, elapsed, api_key, model),
                daemon=True,
            ).start()
        return record

    def _enrich_with_gemini(self, incident_id, img_b64, target_label, pos, elapsed, api_key, model):
        prompt = (
            f"You are JATAYU, an AI aerial first-responder assistant analyzing an overhead drone snapshot "
            f"for target '{target_label}' at arena coordinates ({pos[0]:.2f}, {pos[1]:.2f}) at {elapsed:.1f}s. "
            "Inspect visible terrain/buildings/roads/markers and respond ONLY as JSON with keys: "
            '{"priority": "CRITICAL|STABLE|RECON", "hazard": "LOW|MODERATE|HIGH", '
            '"brief": "2 concise sentences summarizing visible hazards, blocked approaches, and recommended ground action."}'
        )
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 600,
                "responseMimeType": "application/json",
                "thinkingConfig": {"thinkingBudget": 0},
            },
        }
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            parts = body["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1:
                text = text[start:end + 1]
            parsed = json.loads(text)
            with self.lock:
                for inc in self.incidents:
                    if inc.get("id") == incident_id:
                        if parsed.get("priority") in ("CRITICAL", "STABLE", "RECON"):
                            inc["priority"] = parsed["priority"]
                        if parsed.get("hazard") in ("LOW", "MODERATE", "HIGH"):
                            inc["hazard"] = parsed["hazard"]
                        if parsed.get("brief"):
                            inc["brief"] = str(parsed["brief"])
                        inc["ai_engine"] = f"Gemini Vision ({model})"
                        break
        except Exception as error:
            self.get_logger().warning(f"Gemini Vision fallback for incident #{incident_id}: {error}")
            with self.lock:
                for inc in self.incidents:
                    if inc.get("id") == incident_id:
                        inc["ai_engine"] = "Local CV (Fallback)"
                        break

    def send_operator_action(self, action):
        msg = String()
        msg.data = json.dumps({"action": action})
        self.op_pub.publish(msg)
        with self.lock:
            if action == "authorize":
                self.state["aborted"] = False
                self.state["stage"] = "DISPATCH"
                if self.mission_start is None:
                    self.mission_start = time.monotonic()
            elif action == "abort":
                self.state["aborted"] = True
                self.state["hover_hold"] = False
                self.state["stage"] = "REPORT"
            elif action == "hover_on":
                self.state["hover_hold"] = True
            elif action == "hover_off":
                self.state["hover_hold"] = False
            elif action == "rth":
                self.state["hover_hold"] = False
                self.state["aborted"] = False
                self.state["stage"] = "NAVIGATE"
                self.state["active_target"] = "RTH:home:F6"

    def get_telemetry(self):
        with self.lock:
            now = time.monotonic()
            out = dict(self.state)
            out["controller_online"] = (now - self.last_heartbeat) < 1.5
            out["elapsed_sec"] = (now - self.mission_start) if self.mission_start else 0.0
            out["gemini_enabled"] = bool(self.gemini_api_key)
            out["incidents"] = list(self.incidents)
            return out

    def get_jpeg(self):
        with self.lock:
            if self.latest_jpeg is not None:
                return self.latest_jpeg
        blank = np.zeros((480, 480, 3), dtype=np.uint8)
        cv2.putText(blank, "Waiting for camera feed...", (85, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)
        _, buf = cv2.imencode(".jpg", blank)
        return buf.tobytes()


app = Flask(__name__)
ros_node = None


@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)


@app.route("/api/telemetry")
def telemetry():
    return jsonify(ros_node.get_telemetry())


@app.route("/api/command/<action>", methods=["POST"])
def command(action):
    if action not in ("authorize", "abort", "hover_on", "hover_off", "rth"):
        return jsonify({"ok": False, "error": "invalid action"}), 400
    ros_node.send_operator_action(action)
    return jsonify({"ok": True, "action": action})


@app.route("/api/snapshot", methods=["POST"])
def snapshot():
    record = ros_node.capture_incident_snapshot()
    return jsonify({"ok": True, "incident": {k: v for k, v in record.items() if k != "image_b64"}})


@app.route("/api/config", methods=["POST"])
def config():
    data = request.get_json(silent=True) or {}
    key = str(data.get("gemini_api_key", "")).strip()
    with ros_node.lock:
        ros_node.gemini_api_key = key
        key_file = ros_node.key_file
    if key:
        os.makedirs(os.path.dirname(key_file), exist_ok=True)
        with open(key_file, "w", encoding="utf-8") as kf:
            kf.write(key)
        os.chmod(key_file, 0o600)
    return jsonify({"ok": True, "gemini_enabled": bool(key)})


@app.route("/video_feed")
def video_feed():
    def generate():
        while True:
            frame = ros_node.get_jpeg()
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            time.sleep(0.05)

    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


def main(args=None):
    global ros_node
    rclpy.init(args=args)
    ros_node = JatayuDashboardNode()
    executor = MultiThreadedExecutor()
    executor.add_node(ros_node)

    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    ros_node.get_logger().info("JATAYU Web Dashboard running at http://localhost:5050")
    try:
        app.run(host="0.0.0.0", port=5050, threaded=True, use_reloader=False)
    finally:
        ros_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
