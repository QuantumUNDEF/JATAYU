# JATAYU — Human-in-the-Loop Aerial First Response

**Team:** FirstFlight (Kaushendra, Ashutosh, Badal, Devanshu)  
**Event:** 13th Protocol: An AI Hackathon 2026

> *Aerial situational awareness before ground responders arrive.*

---

## Demo Video

- **YouTube:** [Watch JATAYU Demo on YouTube](https://youtu.be/KaqbAzWfRto) (`https://youtu.be/KaqbAzWfRto`)
- **Offline Recording (included):** [`Screencast from 29-11-26 08:38:40 AM IST.webm`](./Screencast%20from%2029-11-26%2008:38:40%20AM%20IST.webm)

---

## Overview

**JATAYU** is a physics-based **MuJoCo + ROS 2 Humble** aerial first-response simulation featuring autonomous obstacle-aware waypoint navigation, real-time vision localization, a **Human-in-the-Loop Web Console**, hard safety controls (**Geofencing, Hover Hold, Emergency Abort, Return-to-Home**), and **Gemini Vision (`gemini-2.5-flash`)** scene intelligence.

### Mission Pipeline
```text
ALERT ──► AUTHORIZATION ──► DISPATCH ──► NAVIGATE ──► OBSERVE ──► REPORT
```

---

## System Architecture

| Component | Package / Node | Role |
|---|---|---|
| **Physics Simulation** | `swift_pico` (`mujoco_bridge`) + `swift_pico_description` | MuJoCo drone dynamics + overhead camera (`1280×1280` via shared-memory ring `swift_pico_image_raw`) |
| **Vision Localization** | `whycode` (`whycode_node`) | Tracks WhyCode marker ID `2` mounted on the drone `(x, y, z, yaw)` |
| **Obstacle-Aware Routing** | `swift_pico` (`waypoint_service`) | ArUco perspective warp + HSV/contour detection + A\* obstacle-avoidance path planning |
| **Flight Controller & Safety** | `swift_pico` (`pico_server`) | Multi-threaded PID action server (`waypoint_navigation`), 3D geofence clamping, mid-flight **Hover Hold** toggle |
| **Mission State Machine** | `swift_pico` (`pico_client`) | Action client managing critical/stable routing, operator approval gate, emergency abort, and RTH & exit |
| **AI Operator Console** | `swift_pico` (`jatayu_dashboard`) | Flask web UI (`http://localhost:5050`), live MJPEG feed, telemetry, operator controls, **Gemini Vision** incident briefs + Local CV fallback, JSON report export |

---

## Prerequisites

- **Ubuntu 22.04 + ROS 2 Humble** (`/opt/ros/humble`)
- **Python 3.10 packages:** `flask`, `opencv-python`, `numpy`, `tf-transformations`, `cv_bridge`
- **Build tools:** `colcon`, `libglfw3-dev`, `Eigen3`

---

## Build Workspace

```bash
cd <workspace_dir>   # directory containing src/
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash
```

*(If deploying into a new path such as `~/pico_ws`, ensure your `src/` sits inside that workspace root before running `colcon build`.)*

---

## Optional: Enable Live Gemini Vision Briefs

The dashboard works offline using its built-in **Local CV** hazard/sector analyzer, and automatically upgrades incident briefs with **Gemini Vision (`gemini-2.5-flash`)** when an API key is provided.

You can provide your key in any of three ways (no keys are stored in the repository):
1. Environment variable before starting the dashboard:
   ```bash
   export GEMINI_API_KEY="YOUR_API_KEY"
   ```
2. Live in the browser: click **`AI: LOCAL CV (SET KEY)`** in the top-right header of `http://localhost:5050`.
3. User config file: `~/.config/jatayu_gemini_key` (`chmod 600`).

---

## Running the Simulation (5 Terminals)

Source ROS 2 and the workspace in every terminal:
```bash
cd /home/kd/Desktop/pico_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
```

### Terminal 1 — MuJoCo Simulation & WhyCode Vision
```bash
ros2 launch swift_pico swift_pico_simulation.launch.py
```

### Terminal 2 — Waypoint Planning Service
```bash
ros2 run swift_pico waypoint_service
```

### Terminal 3 — PID Flight Controller & Geofence Server
```bash
ros2 run swift_pico pico_server
```

### Terminal 4 — Mission Client
Wait for operator approval from the web console (recommended for Human-in-the-Loop demo):
```bash
ros2 run swift_pico pico_client --ros-args -p require_approval:=true
```
*(Or omit `--ros-args -p require_approval:=true` to auto-dispatch immediately.)*

### Terminal 5 — JATAYU Web Dashboard
```bash
export FASTRTPS_DEFAULT_PROFILES_FILE=/home/kd/Desktop/pico_ws/src/swift_pico/config/fastdds_profile.xml
ros2 run swift_pico jatayu_dashboard
```
Open **`http://localhost:5050`** in your browser.

---

## Operator Dashboard Controls

- **AUTHORIZE & DISPATCH:** Approves takeoff and begins mission execution when `require_approval:=true`.
- **HOVER HOLD ↔ RESUME MISSION:** Click once mid-flight to lock and hover at the drone's current `(x, y, z)` position (pausing goal timeouts); click again to resume the active waypoint.
- **EMERGENCY ABORT:** Cancels the active navigation goal immediately and moves mission state to `REPORT`.
- **RTH & EXIT:** Cancels current goals, flies back to Home (`F6`), descends/disarms cleanly, and exits `pico_client`.
- **Capture Snapshot / Download JSON:** Captures a `280×280` cropped aerial view around the drone, runs **Gemini Vision** (or Local CV fallback) to assess hazard severity & ground-approach corridors, and exports the full JSON incident report.
