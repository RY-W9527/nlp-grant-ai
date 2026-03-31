#!/usr/bin/env python3
"""
解析 test_data 目录中的所有文件
"""
import json
import sys
from pathlib import Path
from collections import defaultdict

# 添加 src 路径
sys.path.insert(0, str(Path(__file__).parent / 'src'))

from document_parser.hybrid_document_parser import HybridDocumentParser


def parse_all_files(test_data_dir="test_data", output_dir="test_results"):
    """解析 test_data 目录中的所有文件"""

    test_path = Path(__file__).parent / test_data_dir
    output_path = Path(__file__).parent / output_dir

    if not test_path.exists():
        print(f"❌ 目录不存在: {test_path}")
        return

    # 创建输出目录
    output_path.mkdir(exist_ok=True)

    # 获取所有支持的文件
    all_files = sorted(test_path.glob("*.*"))
    supported = [f for f in all_files if f.suffix.lower() in ['.pdf', '.docx', '.pptx']]

    print(f"找到 {len(supported)} 个文件")
    print(f"输出目录: {output_path}")
    print("=" * 70)

    parser = HybridDocumentParser(debug=False)
    stats = defaultdict(list)

    for i, file_path in enumerate(supported, 1):
        filename = file_path.name

        try:
            print(f"[{i:2d}] 解析: {filename}...", end=" ", flush=True)

            # 解析
            result = parser.parse(str(file_path))

            # 统计
            type_counts = defaultdict(int)
            for section in result.sections:
                type_counts[section.type] += 1

            stats[file_path.suffix.lower()].append({
                'file': filename,
                'sections': len(result.sections),
                'types': dict(type_counts)
            })

            # 保存结果
            output_file = output_path / f"{file_path.stem}.json"
            save_result(result, output_file)

            type_str = ", ".join(f"{k}:{v}" for k, v in sorted(type_counts.items()))
            print(f"✓ {len(result.sections)} 个章节 ({type_str})")

        except Exception as e:
            print(f"❌ 错误: {e}")

    # 打印统计
    print("\n" + "=" * 70)
    print("统计汇总:")
    for ext in sorted(stats.keys()):
        files = stats[ext]
        print(f"\n{ext.upper()} 文件 ({len(files)} 个):")
        for info in files:
            print(f"  {info['file']:40s} - {info['sections']:3d} 个章节")


def save_result(result, output_path):
    """保存解析结果为 JSON"""
    output = {
        "file_name": result.file_name,
        "file_type": result.file_type,
        "sections": [
            {
                "title": s.title,
                "type": s.type,
                "content": s.content if isinstance(s.content, str) else str(s.content)[:500]
            }
            for s in result.sections
        ]
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    parse_all_files()
