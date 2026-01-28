# pipeline.py
import argparse
import json
import re
import os
import sys
import time
import threading
import itertools
import requests
from typing import Dict, Any
from pathlib import Path

# 引入你的 prompts
from prompts import (
    SYSTEM_RULES,
    EVALUATION_PROMPT
)

OLLAMA_URL = "http://localhost:11434/api/generate"

# -----------------------------
# 0. Utility: Progress Spinner
# -----------------------------
class Spinner:
    """一个简单的命令行转圈等待动画"""
    def __init__(self, message="Thinking"):
        self.message = message
        self.stop_running = False
        self.screen_lock = threading.Lock()
        
    def spin(self):
        # 不同的转圈样式
        spinner = itertools.cycle(['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'])
        while not self.stop_running:
            with self.screen_lock:
                sys.stdout.write(f"\r{next(spinner)} {self.message}...")
                sys.stdout.flush()
            time.sleep(0.1)
            
    def __enter__(self):
        self.stop_running = False
        self.thread = threading.Thread(target=self.spin)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_running = True
        self.thread.join()
        sys.stdout.write(f"\r✅ {self.message} Complete!          \n")
        sys.stdout.flush()

# -----------------------------
# 1. Input Processing
# -----------------------------
def load_and_structure_input(json_path: str) -> str:
    """
    将 Grant JSON 转换为 R1 喜欢的结构化文本。
    """
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"❌ Error: File not found at {json_path}")
        return ""
    except json.JSONDecodeError:
        print(f"❌ Error: Invalid JSON file at {json_path}")
        return ""

    details = {}
    if "APPLICATION DETAILS" in data:
        details = data["APPLICATION DETAILS"]
    else:
        for v in data.values():
            if isinstance(v, dict):
                details.update(v)
    
    parts = []
    
    # 按照优先级组装 Context
    mappings = {
        "Scientific Abstract": "=== SCIENTIFIC ABSTRACT ===",
        "Plain English Summary": "=== PLAIN ENGLISH SUMMARY ===",
        "Working with People and Communities Summary": "=== PPI / COMMUNITY PLAN ==="
    }
    
    for key, header in mappings.items():
        if key in details:
            parts.append(f"{header}\n{details[key]}")
        
    full_text = "\n\n".join(parts)
    return full_text

# -----------------------------
# 2. LLM Interaction
# -----------------------------
def clean_json_markdown(text: str) -> str:
    match = re.search(r"```json\s*(.*?)\s*```", text, re.DOTALL)
    if match: return match.group(1)
    
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match: return match.group(0)
        
    return text

def call_deepseek_r1(model: str, context_text: str) -> Dict[str, Any]:
    prompt = EVALUATION_PROMPT.replace("{context_block}", context_text)
    
    payload = {
        "model": model,
        "prompt": prompt,
        "system": SYSTEM_RULES,
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_ctx": 8192,
            "num_predict": 2000
        }
    }
    
    response_text = ""
    
    try:
        # 使用 Spinner 包装 requests 请求
        with Spinner(f"DeepSeek-R1 ({model}) is reasoning"):
            r = requests.post(OLLAMA_URL, json=payload, timeout=600)
            r.raise_for_status()
            response_text = r.json().get("response", "")
        
        # 打印部分思考过程 (只显示前200字符，避免刷屏)
        if "<think>" in response_text:
            thought = response_text.split("</think>")[0].replace("<think>", "").strip()
            # print(f"\n--- Snippet of Thought ---\n{thought[:200]}...\n--------------------------\n")
        
        json_str = clean_json_markdown(response_text)
        return json.loads(json_str), response_text
        
    except json.JSONDecodeError:
        print("\n❌ JSON Parse Error. Saving raw response.")
        return {}, response_text
    except Exception as e:
        print(f"\n❌ API Error: {e}")
        return {}, ""

# -----------------------------
# 3. Main Logic with Path Handling
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    # 只需要输入文件名即可，不需要输入完整路径（虽然完整路径也支持）
    ap.add_argument("--json", required=True, help="Input JSON filename (inside inputs/ folder)")
    ap.add_argument("--model", default="deepseek-r1:8b", help="Ollama model name")
    args = ap.parse_args()

    # --- 1. 路径处理 ---
    # 定义基础文件夹
    BASE_DIR = os.getcwd()
    INPUT_DIR = os.path.join(BASE_DIR, "inputs")
    OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

    # 确保 outputs 文件夹存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 确定输入文件的完整路径
    if os.path.exists(args.json):
        # 用户可能给了绝对路径或相对路径
        input_path = args.json
        filename = os.path.basename(args.json)
    else:
        # 用户可能只给了文件名，去 inputs 文件夹找
        input_path = os.path.join(INPUT_DIR, args.json)
        filename = args.json

    if not os.path.exists(input_path):
        print(f"❌ Critical Error: Input file not found at: {input_path}")
        return

    # 生成输出文件的路径
    # 逻辑: 原文件名去掉 .json 后缀 + _llm.json
    base_name = os.path.splitext(filename)[0]
    output_filename = f"{base_name}_llm.json"
    output_path = os.path.join(OUTPUT_DIR, output_filename)

    print(f"📂 Processing: {filename}")
    print(f"📍 Output will be: outputs/{output_filename}")

    # --- 2. 加载内容 ---
    context_text = load_and_structure_input(input_path)
    
    if len(context_text) < 50:
        print("⚠️ Warning: Extracted text is very short. Check JSON structure.")
        # 即使内容短也继续尝试，或者你可以选择 return

    # --- 3. 调用模型 ---
    result_json, raw_response = call_deepseek_r1(args.model, context_text)

    # --- 4. 保存结果 ---
    final_output = {
        "meta": {
            "model": args.model,
            "source_file": filename,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
        },
        "features": result_json,
        "raw_response": raw_response
    }
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2, ensure_ascii=False)
        
    # --- 5. 简单报告 ---
    print(f"💾 Saved to: {output_path}")
    
    if "aim_method_alignment" in result_json:
        s = result_json["aim_method_alignment"]
        print(f"\n📊 Score Summary for {filename}:")
        print(f"  > Alignment: {s.get('score', 'N/A')}/5")
        print(f"  > Gap:       {result_json.get('knowledge_gap', {}).get('status', 'N/A')}")
        print(f"  > PPI Level: {result_json.get('ppi_integration', {}).get('level', 'N/A')}/3")

if __name__ == "__main__":
    main()
