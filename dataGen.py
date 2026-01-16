import mujoco
import numpy as np
import cv2
import pandas as pd
import os
from PIL import Image # Capital 'I' is critical

# --- 1. SETUP SIMULATION ---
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

def get_image_and_target():
    # Move ball to new random pos
    new_x = np.random.uniform(-0.5, 0.5)
    new_y = np.random.uniform(-0.5, 0.5)
    
    data.qpos[0] = new_x
    data.qpos[1] = new_y
    
    # Step physics
    mujoco.mj_forward(model, data)
    
    # Render
    renderer.update_scene(data, camera="eye")
    img = renderer.render()
    
    # Return image and [x, y, z]
    return img, np.array([new_x, new_y, 0.2])

# --- 2. GENERATE DATA ---
if __name__ == "__main__":
    # Create folders if they don't exist
    os.makedirs("dataset/images", exist_ok=True)
    
    records = []
    print("🚀 Starting Data Generation...")

    for i in range(1000):
        # Call the function defined above
        img_array, pos = get_image_and_target()
        
        # Save Image
        filename = f"img_{i:04d}.png"
        Image.fromarray(img_array).save(f"dataset/images/{filename}")
        
        # Log Data
        records.append({
            "filename": filename, 
            "x": pos[0], 
            "y": pos[1], 
            "z": pos[2]
        })
        
        if i % 100 == 0:
            print(f"Generated {i} samples...")

    # Save CSV
    df = pd.DataFrame(records)
    df.to_csv("dataset/labels.csv", index=False)
    print("✅ DONE. Dataset saved in 'dataset/' folder.")