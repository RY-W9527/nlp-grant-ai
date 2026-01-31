import os

# Import the main extraction function
from src.pdf_parser.pdf_parser import extract_and_save_all_big_boxes


def test_extract_and_save_all():
    """
    Simple manual test for extract_and_save_application_details.

    This script:
    1. Loads a sample PDF using a relative path.
    2. Extracts APPLICATION DETAILS sections.
    3. Saves the result as a JSON file under data/samples/json_data/.
    """

    # Project root assumed to be the working directory
    pdf_path = os.path.join(
        "data",
        "samples",
        "IC00464_after.pdf",
    )

    print("Running extraction on:")
    print(f"  {pdf_path}")

    json_path = extract_and_save_all_big_boxes(
        pdf_path=pdf_path
    )

    print("\nExtraction finished.")
    print("JSON saved to:")
    print(f"  {json_path}")


if __name__ == "__main__":
    test_extract_and_save_all()
