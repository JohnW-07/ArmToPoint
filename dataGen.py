import pandas as pd
import os
from Pillow import image

os.makedirs("dataset/images", exist_ok = True)
records = []

print("Generating dataset")

for i in range(1000):
    img_array, pos = get_image_and_target()

    filename = f"img_{i}.png"
    Image.fromarray(img_array).save(f"dataset/images/{filename}")

    records.append({"filename": filename, "x": pos[0], "y": pos[1], "z": pos[2]})

df = pd.DataFrame(records)
df.to_csv("dataset/labeels.csv")