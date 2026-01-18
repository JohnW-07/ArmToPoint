import mujoco
import numpy as np
import cv2
import torch
import torch.nn as nn
from torchvision import transforms

#nn setup
#architecture: Conv2d -> ReLU -> MaxPool -> linear
class SimpleVisNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128), nn.ReLU(),
            nn.Linear(128, 3)
        )

    def forward(self, x):
        return self.regressor(self.features(x))

# MJC sim setup
xml = """
<mujoco>
  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" />
    <geom name="floor" type="plane" size="2 2 .1" rgba=".9 .9 .9 1" />
    <camera name="eye" pos="0 -1 1" mode="targetbody" target="target_ball"/>
    
    <body name="target_ball" pos="0 0 0.2">
      <joint type="free"/>
      <geom type="sphere" size=".1" rgba="1 0 0 1"/>
    </body>
    
    <body name="hand" pos="0.5 0 0.2">
       <joint type="slide" axis="1 0 0" name="slider_x"/>
       <joint type="slide" axis="0 1 0" name="slider_y"/>
       <geom type="box" size=".05 .05 .05" rgba="0 1 0 1"/>
    </body>
  </worldbody>
</mujoco>
"""

model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=480, width=640)

#load in trained model
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
net = SimpleVisNet().to(device)
try:
    net.load_state_dict(torch.load("robot_brain.pth", map_location=device))
except:
    print("no robot_brain.pth -> run trainer.py")
    exit()
net.eval()

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((64, 64)),
    transforms.ToTensor()
])

# get joint ids
x_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "slider_x")
y_joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "slider_y")

# REMEMBER: joint (ball) takes up indices 0-5 -> slider X is at 6.
dof_x = model.jnt_dofadr[x_joint_id]
dof_y = model.jnt_dofadr[y_joint_id]

print(f"Controller ready. Writing to qvel indices: X={dof_x}, Y={dof_y}")

# main animation + control loop
step = 0
data.qpos[0] = target_x_actual = np.random.uniform(-0.5, 0.5)
data.qpos[1] = target_y_actual = np.random.uniform(-0.5, 0.5)

while True:
    step += 1
    
    # render + inference
    renderer.update_scene(data, camera="eye")
    img = renderer.render()
    
    input_tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        prediction = net(input_tensor).cpu().numpy()[0]
    
    target_x, target_y = prediction[0], prediction[1]
    
    # get current hand pos (global coords  )
    hand_x = data.body("hand").xpos[0]
    hand_y = data.body("hand").xpos[1]
    
    # control logic (basic proportional controller)
    error_x = target_x - hand_x
    error_y = target_y - hand_y
    
    # apply velocities to hand
    speed = 12
    data.qvel[dof_x] = error_x * speed
    data.qvel[dof_y] = error_y * speed
    
    mujoco.mj_step(model, data)
    
    # display + info overlay
    frame = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    cv2.putText(frame, f"Hand: {hand_x:.2f}, {hand_y:.2f}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(frame, f"Pred: {target_x:.2f}, {target_y:.2f}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(frame, f"actual_diff: {target_x_actual - target_x:.2f}, {target_y_actual - target_y:.2f}", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.imshow("Robot View", frame)
    
    # randomly teleport ball and hand every 200 steps
    if step % 200 == 0:
        # move ball
        data.qpos[0] = target_x_actual = np.random.uniform(-0.5, 0.5)
        data.qpos[1] = target_y_actual = np.random.uniform(-0.5, 0.5)
        # reset ball vel
        data.qvel[0:6] = 0 
        
        # reset hand to center
        # REMEMBER: qpos indices for sliders -> 7 and 8
        data.qpos[7] = 0.5 
        data.qpos[8] = 0.0

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()