import argparse
import os
import glob

from src.pdf_parser.pdf_parser import extract_all_big_box_sections, save_json


def main():
    parser = argparse.ArgumentParser(description="Batch parse NIHR PDF files to JSON.")
    parser.add_argument("--input", required=True, help="Input directory containing PDF files")
    parser.add_argument("--output", default=None, help="Output directory for JSON files")
    parser.add_argument("--after", type=int, default=1, choices=[0, 1],
                        help="If 1, only parse *_after.pdf files")
    args = parser.parse_args()

    if args.output is None:
        input_abs = os.path.abspath(args.input)
        args.output = os.path.join(os.path.dirname(input_abs),
                                   os.path.basename(input_abs) + "_json")

    os.makedirs(args.output, exist_ok=True)

    pattern = os.path.join(args.input, "*_after.pdf" if args.after == 1 else "*.pdf")
    pdf_files = sorted(glob.glob(pattern))

    if not pdf_files:
        print(f"No PDF files found matching: {pattern}")
        return

    unsupported = []

    for pdf_path in pdf_files:
        basename = os.path.splitext(os.path.basename(pdf_path))[0]
        json_path = os.path.join(args.output, basename + ".json")
        try:
            sections = extract_all_big_box_sections(pdf_path)
            if not sections:
                print(f"SKIP: {pdf_path} - only Final Application Form is supported, format not recognised")
                unsupported.append(basename)
                continue
            save_json(sections, json_path)
            print(f"OK: {pdf_path} -> {json_path}")
        except Exception as e:
            print(f"FAIL: {pdf_path} -> {e}")

    if unsupported:
        txt_path = os.path.join(args.output, "unsupported_files.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write("\n".join(unsupported) + "\n")
        print(f"Unsupported files logged to: {txt_path}")


if __name__ == "__main__":
    main()
