import os

# Import the main extraction function
from pdf_parser.pdf_parser import extract_and_save_application_details


def test_extract_and_save_application_details():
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
        "IC00494_after.pdf",
    )

    target_headings = [
        "Scientific Abstract",
        "Plain English Summary",
        "Changes from Previous Stage",
        "Working with People and Communities Summary"
    ]

    print("Running extraction on:")
    print(f"  {pdf_path}")

    json_path = extract_and_save_application_details(
        pdf_path=pdf_path,
        target_headings=target_headings,
    )

    print("\nExtraction finished.")
    print("JSON saved to:")
    print(f"  {json_path}")


if __name__ == "__main__":
    test_extract_and_save_application_details()
