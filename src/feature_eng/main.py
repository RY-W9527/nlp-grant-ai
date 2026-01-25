import os
import sys

# Ensure local imports work
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sentence_extract import (
    load_json, 
    get_sections, 
    merge_sections,
    split_text_into_sentences,
    sentence_words_count,
    build_sentence_segment,
    default_structure,
    save_features
)
from evaluator import PlainEnglishEvaluator

def main():
    # --- 1. Path Configurations ---
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(os.path.dirname(current_dir))
    input_dir = os.path.join(project_root, "data", "samples", "json_data")
    output_dir = os.path.join(current_dir, "feature_data")
    
    filename = "IC00494_after.json"
    
    # --- 2. Initialization ---
    nlp = build_sentence_segment()
    evaluator = PlainEnglishEvaluator()
    
    raw_data = load_json(input_dir, filename)
    sections = get_sections(raw_data, default_structure)
    
    # --- 3. Global Metrics (Based on ALL sections) ---
    # Merge all text sections for a general overview
    full_text = merge_sections(sections, default_structure)
    all_sentences = split_text_into_sentences(full_text, nlp)
    all_word_counts = sentence_words_count(all_sentences)
    
    total_sentences = len(all_sentences)
    total_words_all = sum(all_word_counts)
    avg_sentence_length = total_words_all / total_sentences if total_sentences > 0 else 0
    
    long_sents = [count for count in all_word_counts if count >= 30]
    long_sentence_ratio = len(long_sents) / total_sentences if total_sentences > 0 else 0

    # --- 4. Plain English Specific Analysis ---
    # Extract only the summary for readability scoring
    summary_text = sections.get("Plain English Summary", "")
    
    # Initialize readability result to avoid errors if summary is missing
    readability_results = {}
    
    if summary_text:
        # Calculate summary-specific word count for the evaluator denominator
        summary_sentences = split_text_into_sentences(summary_text, nlp)
        summary_total_words = sum(sentence_words_count(summary_sentences))
        
        # Use evaluator ONLY on this section
        readability_results = evaluator.analyze_text(summary_text, summary_total_words)

    # --- 5. Consolidate Final Output ---
    output_data = {
        # Global metrics (all sections)
        "total_sentences": total_sentences,
        "avg_sentence_length": round(avg_sentence_length, 2),
        "long_sentence_ratio": round(long_sentence_ratio, 4),
        # Summary-specific readability metrics
        "plain_english_analysis": readability_results
    }

    # --- 6. Export ---
    save_features(output_data, output_dir, filename)

if __name__ == "__main__":
    main()