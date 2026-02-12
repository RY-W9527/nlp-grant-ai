import json
import os
import shutil

current_dir = os.path.dirname(os.path.abspath(__file__))
input_dir = current_dir                                      # 原始 json 文件目录
output_dir = os.path.join(current_dir, "filtered_jsons")     # 筛选后的目录

os.makedirs(output_dir, exist_ok=True)

for filename in os.listdir(input_dir):
    if not filename.endswith(".json"):
        continue

    file_path = os.path.join(input_dir, filename)

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 核心判断
        if data.get("funding_result") in [0, 1]:
            shutil.copy(file_path, output_dir)

    except Exception as e:
        print(f"❌ Error processing {filename}: {e}")

print("✅ Done filtering JSON files.")
