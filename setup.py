import mujoco
import numpy as np
import cv2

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

# Import mjc model from xml + setup renderer
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=480, width=640)

def get_image_and_target():
    # Move ball to new random pos
    new_x = np.random.uniform(-0.5, 0.5)
    new_y = np.random.uniform(-0.5, 0.5)
    
    data.qpos[0] = new_x
    data.qpos[1] = new_y

    # Step physics to update geom
    mujoco.mj_forward(model, data)

    # Render
    renderer.update_scene(data, camera="eye")
    img = renderer.render()

    # Output image and coords (MUST BE A LIST inside the array)
    # Added 0.2 (Z-height) back so your Neural Net doesn't break later
    return img, np.array([new_x, new_y, 0.2]) 

img, target = get_image_and_target()

# Fixed "waitKey" capitalization
cv2.imshow("View", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
cv2.waitKey(0) 

print(f"Generated data: target at: {target}")