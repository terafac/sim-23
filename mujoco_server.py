# mujoco_server.py  (full updated file)
import mujoco
import mujoco.viewer
import threading
import time
import asyncio
from aiohttp import web
import json
import os
import xml.etree.ElementTree as ET
import math
import random

# ---------------------------
# Config
# ---------------------------
XML_PATH = "pingpong.xml"
HTTP_PORT = 8000
SIM_SLEEP = 0.016            # viewer loop sleep target (~60Hz)
PLANK_POS_LIMIT_MIN = -4.0  # user-specified clamp for positions
PLANK_POS_LIMIT_MAX = 4.0

# explicit joint names from your XML
PLANK_BOTTOM_JOINT = "paddle_bottom_slide"
PLANK_TOP_JOINT = "paddle_top_slide"

# Globals
model = None
data = None
lock = threading.Lock()

# ---- New globals for scoring ----
score_top = 0
score_bottom = 0
last_score_time = 0.0         # simple cooldown to avoid double counting
SCORE_COOLDOWN = 0.2         # seconds

# Preserve the original fixed speed components used previously (10,10).
# Use this to compute the fixed speed magnitude we keep constant on resets.
_ORIG_VX_COMPONENT = 10.0
_ORIG_VY_COMPONENT = 10.0
SPEED_MAG = math.hypot(_ORIG_VX_COMPONENT, _ORIG_VY_COMPONENT)  # ~14.1421

# ---------------------------
# Helpers (fixed)
# ---------------------------
def clamp_pos(p):
    return max(PLANK_POS_LIMIT_MIN, min(PLANK_POS_LIMIT_MAX, float(p)))


def list_joints_from_xml(xml_path):
    """Return list of joint names found in the XML file (order preserved)."""
    if not os.path.exists(xml_path):
        return []
    tree = ET.parse(xml_path)
    root = tree.getroot()
    names = []
    for j in root.findall(".//joint"):
        name = j.get("name")
        if name:
            names.append(name)
    return names


def _next_qpos_addr_for_joint(jid):
    """Return qpos address of next joint, or model.nq if last joint."""
    # model.njnt is number of joints
    njnt = int(model.njnt)
    if jid + 1 < njnt:
        return int(model.jnt_qposadr[jid + 1])
    else:
        return int(model.nq)


def _next_dof_addr_for_joint(jid):
    """Return dof address of next joint, or model.nv if last joint."""
    njnt = int(model.njnt)
    if jid + 1 < njnt:
        return int(model.jnt_dofadr[jid + 1])
    else:
        return int(model.nv)


def get_joint_info(jname):
    """
    Return (jid, qpos_addr, dof_addr, dof_num)
    If joint not found -> ( -1, None, None, None)
    """
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    if jid == -1:
        return -1, None, None, None

    qpos_addr = int(model.jnt_qposadr[jid])
    dof_addr = int(model.jnt_dofadr[jid])

    # compute dof_num robustly (some mujoco bindings lack jnt_dofnum)
    next_dof_addr = _next_dof_addr_for_joint(jid)
    dof_num = int(next_dof_addr - dof_addr)

    return jid, qpos_addr, dof_addr, dof_num


def apply_joint_position_by_qpos(jname, pos):
    """
    Set joint position directly (qpos), zero joint qvel/dof velocities,
    zero actuator controls (so motors don't fight), and call mj_forward.
    Must be called under lock if the sim/rendering threads are running.
    """
    jid, qpos_addr, dof_addr, dof_num = get_joint_info(jname)
    if jid == -1:
        raise ValueError(f"joint '{jname}' not found")

    # clamp
    pos_clamped = clamp_pos(pos)

    # set qpos, zero qvel for corresponding DOFs
    data.qpos[qpos_addr] = pos_clamped
    # Zero DOF velocities if any
    for i in range(dof_num):
        data.qvel[dof_addr + i] = 0.0

    # Zero all actuator controls to avoid motor override (simple safe choice)
    if data.ctrl is not None and data.ctrl.shape[0] > 0:
        data.ctrl[:] = 0.0

    # forward kinematics so change takes effect immediately
    mujoco.mj_forward(model, data)

    return pos_clamped


# ---------------------------
# New: ball reset (fixed speed, randomized angle)
# ---------------------------
def reset_ball(speed_mag=SPEED_MAG, toward=None, max_angle_deg=30.0):
    """
    Reset ball to center (qpos 0,0) and set qvel for its DOFs.
    - speed_mag: fixed total speed magnitude (kept constant).
    - toward: "top" -> vy positive, "bottom" -> vy negative, None -> random sign.
    - max_angle_deg: maximum angular deviation from vertical (degrees).
    The angle is chosen relative to vertical; vx = speed * sin(angle), vy = speed * cos(angle).
    """
    with lock:
        # get joint info for ball DOFs
        jid_x, qpos_x, dof_x, dof_num_x = get_joint_info("ball_x")
        jid_y, qpos_y, dof_y, dof_num_y = get_joint_info("ball_y")

        if jid_x == -1 or jid_y == -1:
            print("reset_ball: ball joints not found!")
            return

        # center the ball
        data.qpos[qpos_x] = 0.0
        data.qpos[qpos_y] = 0.0

        # zero velocities for those DOFs
        for i in range(dof_num_x):
            data.qvel[dof_x + i] = 0.0
        for i in range(dof_num_y):
            data.qvel[dof_y + i] = 0.0

        # pick a random angle within [-max_angle_deg, +max_angle_deg] degrees about vertical
        angle_deg = random.uniform(-max_angle_deg, max_angle_deg)
        angle_rad = math.radians(angle_deg)

        # compute components keeping magnitude fixed
        vx = speed_mag * math.sin(angle_rad)    # horizontal component
        vy_mag = speed_mag * math.cos(angle_rad)  # vertical magnitude (positive)

        # set vertical direction according to 'toward'
        if toward == "top":
            vy = abs(vy_mag)
        elif toward == "bottom":
            vy = -abs(vy_mag)
        else:
            vy = vy_mag if random.choice([True, False]) else -vy_mag

        # defensive assignment (first DOF for each joint)
        try:
            data.qvel[dof_x] = float(vx)
            data.qvel[dof_y] = float(vy)
        except Exception:
            # ignore if indices out-of-range
            pass

        # zero actuators to avoid interference
        if data.ctrl is not None and data.ctrl.shape[0] > 0:
            data.ctrl[:] = 0.0

        mujoco.mj_forward(model, data)


# ---------------------------
# Simulation loop (viewer runs here)
# ---------------------------
def simulation_loop():
    global model, data, score_top, score_bottom, last_score_time

    # set an initial velocity for ball DOF indices (your previous assumption)
    with lock:
        if data is not None and data.qvel.shape[0] > 3:
            try:
                # keep original behavior: put the initial fixed components as before
                data.qvel[2] = _ORIG_VX_COMPONENT
                data.qvel[3] = _ORIG_VY_COMPONENT
            except Exception:
                pass

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            start = time.time()
            mujoco.mj_step(model, data)

            # ---------- Collision & scoring check ----------
            # We check contacts and award points if ball hits the top_wall or bottom_wall.
            # If the ball hits bottom_wall -> top player scores.
            # If the ball hits top_wall -> bottom player scores.
            # Use a small cooldown to avoid double counting the same contact.
            current_time = time.time()
            if data is not None and getattr(data, "ncon", 0) > 0:
                # iterate contacts
                for i in range(int(data.ncon)):
                    c = data.contact[i]
                    g1 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1)
                    g2 = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2)

                    # try to read penetration distance; default to 0 if not available
                    try:
                        dist_val = float(c.dist)
                    except Exception:
                        dist_val = 0.0

                    # guard with cooldown
                    if current_time - last_score_time < SCORE_COOLDOWN:
                        continue

                    # ball vs bottom_wall -> top scores
                    if ("ball_geom" in (g1, g2)) and ("bottom_wall" in (g1, g2)) and dist_val <= 0.0:
                        score_top += 1
                        last_score_time = current_time
                        print(f"SCORE: top +1  (top={score_top}  bottom={score_bottom})  -- ball hit bottom_wall")
                        # reset the ball toward "top" but keep fixed speed, randomized angle
                        reset_ball(speed_mag=SPEED_MAG, toward="top", max_angle_deg=30.0)
                        break

                    # ball vs top_wall -> bottom scores
                    if ("ball_geom" in (g1, g2)) and ("player1" in (g1, g2)) and dist_val <= 0.0:
                        score_bottom += 1
                        last_score_time = current_time
                        print(f"SCORE: player2 +1  (player1={score_top}  player2={score_bottom})  -- ball hit player1")
                        # reset the ball toward "bottom" with same fixed speed
                        reset_ball(speed_mag=SPEED_MAG, toward="bottom", max_angle_deg=30.0)
                        break

            # end collision check
            viewer.sync()
            time.sleep(max(0, SIM_SLEEP - (time.time() - start)))


# ---------------------------
# Camera render loop (optional)
# ---------------------------
def multi_cam_tracker_loop(width=640, height=480):
    renderer = mujoco.Renderer(model, height, width)
    cam1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam1")
    cam2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "cam2")
    if cam1_id == -1 and cam2_id == -1:
        return

    import cv2
    print("Starting camera preview (press ESC in an OpenCV window to close).")
    while True:
        with lock:
            if cam1_id != -1:
                renderer.update_scene(data, camera=cam1_id)
                img1 = renderer.render()
                bgr1 = cv2.cvtColor(img1, cv2.COLOR_RGB2BGR)
                cv2.imshow("MuJoCo Cam1", bgr1)
            if cam2_id != -1:
                renderer.update_scene(data, camera=cam2_id)
                img2 = renderer.render()
                bgr2 = cv2.cvtColor(img2, cv2.COLOR_RGB2BGR)
                cv2.imshow("MuJoCo Cam2", bgr2)

        if cv2.waitKey(1) & 0xFF == 27:
            break
    cv2.destroyAllWindows()


# ---------------------------
# HTTP API (aiohttp)
# ---------------------------
async def pingpong_xml(request):
    if not os.path.exists(XML_PATH):
        return web.json_response({"ok": False, "error": "xml_not_found"}, status=404)
    return web.FileResponse(XML_PATH)


async def joints_list(request):
    xml_joints = list_joints_from_xml(XML_PATH)
    if model is None:
        return web.json_response({"ok": True, "xml_joints": xml_joints, "model_loaded": False})
    info = []
    for name in xml_joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid == -1:
            info.append({"name": name, "found": False})
        else:
            qpos_addr = int(model.jnt_qposadr[jid])
            # compute dof_num robustly
            _, _, dof_addr, dof_num = get_joint_info(name)
            info.append({"name": name, "found": True, "jid": int(jid), "qpos_addr": qpos_addr, "dof_addr": dof_addr, "dof_num": dof_num})
    return web.json_response({"ok": True, "xml_joints": xml_joints, "model_loaded": True, "joints": info})


async def set_joint(request):
    try:
        payload = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
    if "name" not in payload or "pos" not in payload:
        return web.json_response({"ok": False, "error": "missing_name_or_pos"}, status=400)
    name = payload["name"]
    try:
        pos = float(payload["pos"])
    except Exception:
        return web.json_response({"ok": False, "error": "pos_not_number"}, status=400)

    with lock:
        try:
            prev_val = None
            jid, qpos_addr, dof_addr, dof_num = get_joint_info(name)
            if jid == -1:
                return web.json_response({"ok": False, "error": "joint_not_found", "name": name}, status=404)
            prev_val = float(data.qpos[qpos_addr])
            applied = apply_joint_position_by_qpos(name, pos)
            return web.json_response({"ok": True, "name": name, "requested": pos, "applied": applied, "previous": prev_val})
        except Exception as e:
            return web.json_response({"ok": False, "error": "exception", "detail": str(e)}, status=500)


async def set_plank_position(request):
    which = request.match_info.get("which")
    try:
        payload = await request.json()
    except Exception:
        return web.json_response({"ok": False, "error": "invalid_json"}, status=400)
    if "pos" not in payload:
        return web.json_response({"ok": False, "error": "missing_pos"}, status=400)
    try:
        pos = float(payload["pos"])
    except Exception:
        return web.json_response({"ok": False, "error": "pos_not_number"}, status=400)

    if which == "1":
        joint_name = PLANK_BOTTOM_JOINT
    elif which == "2":
        joint_name = PLANK_TOP_JOINT
    else:
        return web.json_response({"ok": False, "error": "invalid_plank_id"}, status=400)

    with lock:
        try:
            jid, qpos_addr, dof_addr, dof_num = get_joint_info(joint_name)
            if jid == -1:
                return web.json_response({"ok": False, "error": "joint_not_found", "joint": joint_name}, status=404)
            prev = float(data.qpos[qpos_addr])
            applied = apply_joint_position_by_qpos(joint_name, pos)
            return web.json_response({"ok": True, "plank": which, "joint": joint_name, "requested": pos, "applied": applied, "previous": prev})
        except Exception as e:
            return web.json_response({"ok": False, "error": "exception", "detail": str(e)}, status=500)


async def get_plank_position(request):
    which = request.match_info.get("which")
    if which == "1":
        joint_name = PLANK_BOTTOM_JOINT
    elif which == "2":
        joint_name = PLANK_TOP_JOINT
    else:
        return web.json_response({"ok": False, "error": "invalid_plank_id"}, status=400)

    jid, qpos_addr, dof_addr, dof_num = get_joint_info(joint_name)
    if jid == -1:
        return web.json_response({"ok": False, "error": "joint_not_found", "joint": joint_name}, status=404)
    with lock:
        val = float(data.qpos[qpos_addr])
    return web.json_response({"ok": True, "plank": which, "joint": joint_name, "position": val})


# New: score endpoint
async def get_score(request):
    global score_top, score_bottom
    # return current scores
    return web.json_response({"ok": True, "score": {"top": int(score_top), "bottom": int(score_bottom)}})


def start_http_server_in_thread():
    def _run():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        app = web.Application()
        app.add_routes([
            web.get("/pingpong_xml", pingpong_xml),
            web.get("/joints", joints_list),
            web.post("/set_joint", set_joint),
            web.post("/plank/{which}", set_plank_position),
            web.get("/plank/{which}", get_plank_position),
            web.get("/score", get_score),   # score endpoint
        ])

        runner = web.AppRunner(app)

        async def _start():
            await runner.setup()
            site = web.TCPSite(runner, "0.0.0.0", HTTP_PORT)
            await site.start()
            print(f"HTTP server started on http://0.0.0.0:{HTTP_PORT}")

        loop.run_until_complete(_start())
        try:
            loop.run_forever()
        finally:
            loop.run_until_complete(runner.cleanup())

    t = threading.Thread(target=_run, daemon=True)
    t.start()
    return t


# ---------------------------
# Main entry
# ---------------------------
def main():
    global model, data
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    # Print a short summary so you can see joint names / qpos mapping
    print("Joints found in XML:", list_joints_from_xml(XML_PATH))
    # Also print a couple of helpful joint addresses for quick inspection
    for name in (PLANK_BOTTOM_JOINT, PLANK_TOP_JOINT):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        print(f"Joint '{name}' -> jid {jid}")
        if jid != -1:
            # robust qpos/dof printing without relying on jnt_dofnum attribute
            qpos_addr = int(model.jnt_qposadr[jid])
            dof_addr = int(model.jnt_dofadr[jid])
            # compute dof_num using next-dof address
            next_dof_addr = _next_dof_addr_for_joint(jid)
            dof_num = int(next_dof_addr - dof_addr)
            print(" qpos adr:", qpos_addr, "dof adr:", dof_addr, "dof num:", dof_num)

    # Start HTTP server
    start_http_server_in_thread()

    # Start simulation (viewer) in separate thread
    sim_thread = threading.Thread(target=simulation_loop, daemon=True)
    sim_thread.start()

    # Give sim a moment to boot and then start camera loop in main thread (optional)
    time.sleep(0.5)
    try:
        multi_cam_tracker_loop()
    except Exception:
        pass

    # Keep main alive while threads run
    while True:
        time.sleep(1.0)


if __name__ == "__main__":
    main()
