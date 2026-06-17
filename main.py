import mujoco
import mujoco.viewer
import numpy as np
import random
import time

model = mujoco.MjModel.from_xml_path("test_scene.xml")
data = mujoco.MjData(model)

ready_q = np.array([0.0, -0.4, 0.0, -2.0, 0.0, 0.9, -0.77])

mujoco.mj_resetData(model, data)
data.qpos[:7] = ready_q
mujoco.mj_forward(model, data)

hand_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "hand")
ball_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "ball")

ball_jnt = model.body_jntadr[ball_id]
ball_qpos = model.jnt_qposadr[ball_jnt]
ball_qvel = model.jnt_dofadr[ball_jnt]

def serve_ball():
    y = random.uniform(-0.25, 0.25)
    data.qpos[ball_qpos:ball_qpos+3] = [2.4, y, 0.95]
    data.qvel[ball_qvel:ball_qvel+3] = [-3.2, -0.2*y, 0.8]
    data.qpos[ball_qpos+3:ball_qpos+7] = [1,0,0,0]
    data.qvel[ball_qvel+3:ball_qvel+6] = [0,0,0]
    mujoco.mj_forward(model, data)

serve_ball()

SAFE_Z = 0.92 
target_pos = np.array([0.75, 0.0, SAFE_Z + 0.05])

with mujoco.viewer.launch_passive(model, data) as viewer:

    while viewer.is_running():

        ball_pos = data.xpos[ball_id].copy()
        ball_vel = data.qvel[ball_qvel:ball_qvel+3].copy()
        hand_pos = data.xpos[hand_id].copy()

        if ball_pos[2] < 0.0 or ball_pos[0] < -0.2:
            serve_ball()

        strike_x = 0.78

        if ball_vel[0] < -0.05 and ball_pos[0] > 0.4:

            t_hit = (strike_x - ball_pos[0]) / ball_vel[0]

            if -0.2 < t_hit < 1.5:  
                
                pred_y = ball_pos[1] + ball_vel[1] * t_hit
                pred_z = (
                    ball_pos[2]
                    + ball_vel[2] * t_hit
                    - 0.5 * 9.81 * t_hit * t_hit
                )

                pred_y = np.clip(pred_y, -0.45, 0.45)
                pred_z = np.clip(pred_z, SAFE_Z, 1.20)

                if t_hit > 0.12:
                    current_x = strike_x - 0.06 
                else:
                    current_x = strike_x + 0.12 

                target_pos = np.array([current_x, pred_y, pred_z])

        elif ball_vel[0] > 0.0 and 0.4 < ball_pos[0] < 1.2:
            target_pos = np.array([strike_x + 0.15, hand_pos[1], hand_pos[2]])

        else:
            target_pos = np.array([
                0.70, 
                hand_pos[1] * 0.95, 
                SAFE_Z + 0.05
            ])

        target_pos[2] = max(target_pos[2], SAFE_Z)

        target_pos = 0.85 * target_pos + 0.15 * hand_pos
        error = target_pos - hand_pos

        jacp = np.zeros((3, model.nv))
        mujoco.mj_jacBody(model, data, jacp, None, hand_id)
        J = jacp[:, :7]

        damping = 0.05
        Jpinv = J.T @ np.linalg.inv(
            J @ J.T + damping * damping * np.eye(3)
        )

        dq_task = 4.0 * (Jpinv @ error)

        N = np.eye(7) - Jpinv @ J
        dq_posture = 0.15 * (N @ (ready_q - data.qpos[:7]))

        dq = dq_task + dq_posture
        data.ctrl[:7] = data.qpos[:7] + dq

        mujoco.mj_step(model, data)
        viewer.sync()
        time.sleep(0.002)
