# 🏓 MuJoCo Ping Pong Server

This project implements a **Ping Pong game simulation** using [MuJoCo](https://mujoco.readthedocs.io/) physics engine. It provides an **interactive HTTP API** for controlling paddles, tracking the ball, scoring points, and visualizing the game via the MuJoCo viewer and OpenCV camera feeds.

---

## 🚀 Features

* **Physics simulation** powered by MuJoCo.
* **REST API** with endpoints to control paddles, serve/reset the ball, and fetch scores.
* **Automatic scoring system** when the ball misses a paddle and hits the back wall.
* **Ball reset with randomized angle** but constant speed to keep gameplay dynamic.
* **Visualization** using both MuJoCo viewer and OpenCV camera preview windows.

---

## 📂 Files

* **`pingpong.xml`**: MuJoCo model definition.

  * Defines walls, paddles, ball, and cameras.
* **`mujoco_server.py`**: Python server and simulation controller.

  * Handles simulation loop, scoring, ball reset, paddle control, and REST API.

---

## ⚙️ Setup

1. Install requirements:

   ```bash
   pip install -r requirements.txt
   ```

2. Ensure MuJoCo is installed and working.

3. Run the server:

   ```bash
   python mujoco_server.py
   ```

4. The HTTP server starts at **[http://127.0.0.1:8000](http://127.0.0.1:8000)**.

---

## 🔧 Elements Explained

### 🔹 Ball

* **Joints**: `ball_x` (slide on X-axis), `ball_y` (slide on Y-axis).
* **Initial Velocity**: set in code (`qvel[2] = 10`, `qvel[3] = 10`).
* **Reset Function**: when a point is scored, the ball is reset to the center with a **randomized angle** but **constant speed magnitude** (~14.14 units).
* **Modifiable**: You can tweak velocity logic in `reset_ball()` in `mujoco_server.py`.

### 🔹 Paddles

* **Slide Joints**: `paddle_bottom_slide`, `paddle_top_slide` (move only horizontally).
* **Control Range**: -5 to +5 (in XML), with clamped limits in code.
* **Actuators**: motors defined in XML allow force-based control, but here we set positions directly via the API.

### 🔹 Walls

* **Top/Bottom Walls**: if the ball hits these → a point is awarded to the opposite player.
* **Left/Right Walls**: keep the ball in play (bounce).

### 🔹 Cameras

* **cam1 / cam2**: attached to paddles.
* **top_view**: above the table.
* OpenCV windows (`imshow`) render real-time previews.

### 🔹 Can We Change Properties via Dashboard?

* **MuJoCo Viewer Dashboard** allows adjusting:

  * Rendering properties (lighting, visualization).
  * Camera viewpoints.
* **Physics parameters (mass, friction, velocity limits, geom sizes)** can only be changed in `pingpong.xml` or programmatically in code, **not via the viewer dashboard**.

---

## 🌐 API Endpoints

### 1. Set Paddle Position

Bottom paddle → `pos = 2.0`:

```bash
curl -X POST http://127.0.0.1:8000/plank/1 \
  -H "Content-Type: application/json" \
  -d '{"pos": 2.0}'
```

Top paddle → `pos = -1.5`:

```bash
curl -X POST http://127.0.0.1:8000/plank/2 \
  -H "Content-Type: application/json" \
  -d '{"pos": -1.5}'
```

### 2. Get Paddle Position

```bash
curl http://127.0.0.1:8000/plank/1
curl http://127.0.0.1:8000/plank/2
```

### 3. Get Score

```bash
curl http://127.0.0.1:8000/score
```

Example response:

```json
{"ok": true, "score": {"top": 1, "bottom": 2}}
```

---

## 🛠️ How the System Works

1. **Start Simulation** → launches MuJoCo viewer and physics loop.
2. **Ball Moves** → with constant speed, bouncing off walls and paddles.
3. **Collision Check** → detects if ball hits top/bottom walls.

   * If **ball hits bottom wall** → Top player scores.
   * If **ball hits top wall** → Bottom player scores.
4. **Reset Ball** → new serve with randomized angle but fixed speed.
5. **Players Control Paddles** → using REST API calls.

This creates a continuous rally system where missing the ball awards a point to the opponent.

