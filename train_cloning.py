import mujoco
import mujoco.viewer
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
import time

class PingPongStudent(nn.Module):
    def __init__(self):
        super(PingPongStudent, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, 3)
        )

    def forward(self, state):
        return self.net(state)

def get_expert_target(ball_pos, ball_vel, hand_pos, has_hit):
    SAFE_Z = 0.98 
    strike_x = 0.85 
    
    if has_hit and ball_vel[0] < 0:
        return np.array([0.70, 0.0, SAFE_Z + 0.10])

    if ball_vel[0] < -0.05 and ball_pos[0] > 0.4:
        t_hit = (strike_x - ball_pos[0]) / ball_vel[0]
        
        if 0.0 < t_hit < 0.6:  
            pred_y = ball_pos[1] + ball_vel[1] * t_hit
            pred_z = ball_pos[2] + ball_vel[2] * t_hit - 0.5 * 9.81 * t_hit * t_hit
            
            pred_y = np.clip(pred_y, -0.45, 0.45)
            target_z = max(SAFE_Z, pred_z - 0.05)

            if t_hit > 0.12:
                current_x = strike_x - 0.15 
            else:
                current_x = strike_x + 0.30 
                target_z += 0.10 
                
            return np.array([current_x, pred_y, target_z])
        else:
            return np.array([0.70, ball_pos[1], SAFE_Z + 0.10])

    elif ball_vel[0] > 0.0 and 0.4 < ball_pos[0] < 1.3:
        return np.array([strike_x + 0.20, hand_pos[1], SAFE_Z + 0.20])

    return np.array([0.70, 0.0, SAFE_Z + 0.10])

def serve_ball(data, model, qpos_adr, qvel_adr):
    y = random.uniform(-0.25, 0.25)
    data.qpos[qpos_adr:qpos_adr+3] = [2.4, y, 0.95]
    data.qvel[qvel_adr:qvel_adr+3] = [-3.2, -0.2*y, 0.8]
    data.qpos[qpos_adr+3:qpos_adr+7] = [1,0,0,0]
    data.qvel[qvel_adr+3:qvel_adr+6] = [0,0,0]
    mujoco.mj_forward(model, data)

def train_imitation():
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
    
    student = PingPongStudent()
    
    try:
        student.load_state_dict(torch.load("student_model.pth"))
    except FileNotFoundError:
        pass

    optimizer = optim.Adam(student.parameters(), lr=0.005)
    loss_fn = nn.MSELoss() 
    
    serve_ball(data, model, ball_qpos, ball_qvel)
    
    episode = 1
    total_loss = 0
    steps = 0

    has_hit = False
    
    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running():
            with viewer.lock():
                ball_pos = data.xpos[ball_id].copy()
                ball_vel = data.qvel[ball_qvel:ball_qvel+3].copy()
                hand_pos = data.xpos[hand_id].copy()

                if ball_vel[0] > 0.2 and ball_pos[0] < 1.2:
                    has_hit = True
                
                state_np = np.concatenate([ball_pos, ball_vel, hand_pos])
                state_tensor = torch.FloatTensor(state_np)

                expert_target_np = get_expert_target(ball_pos, ball_vel, hand_pos, has_hit)
                expert_target_tensor = torch.FloatTensor(expert_target_np)
                
                student_target_tensor = student(state_tensor)
                
                loss = loss_fn(student_target_tensor, expert_target_tensor)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                steps += 1
                
                target_pos = expert_target_np
                target_pos = 0.85 * target_pos + 0.15 * hand_pos
                
                error = target_pos - hand_pos
                jacp = np.zeros((3, model.nv))
                mujoco.mj_jacBody(model, data, jacp, None, hand_id)
                J = jacp[:, :7]
                
                Jpinv = J.T @ np.linalg.inv(J @ J.T + 0.05**2 * np.eye(3))
                dq_task = 4.0 * (Jpinv @ error)
                
                N = np.eye(7) - Jpinv @ J
                dq_posture = 0.25 * (N @ (ready_q - data.qpos[:7]))
                dq = dq_task + dq_posture
                
                dq = np.clip(dq, -0.6, 0.6) 
                
                data.ctrl[:7] = data.qpos[:7] + dq
                
                mujoco.mj_step(model, data)

                if ball_pos[2] < 0.0 or ball_pos[0] < -0.2:
                    avg_loss = total_loss / steps
                    print(f"Epizod: {episode:04d} | Średni błąd (Loss): {avg_loss:.6f}")
                    
                    if episode % 10 == 0:
                        torch.save(student.state_dict(), "student_model.pth")
                        print(">>> Zapisano wiedzę na dysk <<<")

                    has_hit = False 
                    serve_ball(data, model, ball_qpos, ball_qvel)
                    mujoco.mj_forward(model, data) 
                    
                    total_loss = 0
                    steps = 0
                    episode += 1
                    
            viewer.sync()
            time.sleep(0.002)

if __name__ == "__main__":
    train_imitation()