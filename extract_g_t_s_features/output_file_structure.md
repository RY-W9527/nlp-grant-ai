# Output File Structure: `gts_features.json`

This document explains the **structure and semantics** of the output file produced by the feature extraction pipeline.

The file represents a **transparent, evidence-based feature layer**, designed to be auditable, reproducible, and suitable for downstream modelling or analysis.

---

## 1. Top-Level Structure

```json
{
  "schema_version": "v0.1",
  "module": "general_training_sites_support",
  "input_sections_present": [...],
  "features": {...},
  "extraction_rules": {...}
}
```

---

## 2. Metadata Fields

### 2.1 `schema_version`
Indicates the version of the feature schema used to generate this file.

**Purpose:**
- Enables backward compatibility
- Allows controlled evolution of features and structure

---

### 2.2 `module`
Identifies which assessment module this file corresponds to.

**Example:**
```json
"module": "general_training_sites_support"
```

This allows multiple independent modules (e.g. research design, PPI, ethics) to be combined later.

---

### 2.3 `input_sections_present`
A list of application sections that were available and used during extraction.

**Purpose:**
- Ensures transparency about data availability
- Prevents misinterpretation of missing features

---

## 3. Core Content: `features`

```json
"features": {
  "general": {...},
  "training_and_development": {...},
  "sites_and_support": {...}
}
```

Each subsection corresponds directly to a **criteria category**.

---

## 4. Feature Object Structure

Each feature follows the same internal schema:

```json
"feature_name": {
  "value": true | false | null | number,
  "evidence": [
    {
      "quote": "verbatim text",
      "section": "source section",
      "span_hint": "extraction rationale"
    }
  ]
}
```

---

### 4.1 `value`
The structured signal used for downstream analysis.

**Semantics:**
- `true` / `false`: binary features
- integer: count-based features
- `null`: feature not discussed in the application

> Important: `null` does **not** mean negative quality; it means missing information.

---

### 4.2 `evidence`
A list of verbatim text snippets supporting the assigned value.

**Properties:**
- Quotes are copied exactly from the application
- Each quote is linked to a specific section
- Maximum number of evidence items is capped

This design prevents hallucinated features and supports human audit.

---

### 4.3 `quote`
The exact substring extracted from the application text.

---

### 4.4 `section`
The application section from which the quote was taken.

---

### 4.5 `span_hint`
A short explanation of *why* this quote supports the feature.

**Purpose:**
- Debugging
- Error analysis
- Human interpretability

---

## 5. Extraction Rules

```json
"extraction_rules": {
  "evidence_required_if_positive": true,
  "evidence_must_be_verbatim": true,
  "max_evidence_per_field": 2,
  "section_routing": {...}
}
```

These rules describe **how features were extracted**, not the features themselves.

---

### 5.1 `evidence_required_if_positive`
Ensures that no positive feature value exists without textual evidence.

---

### 5.2 `evidence_must_be_verbatim`
Guarantees that evidence quotes are copied directly from the source text.

---

### 5.3 `max_evidence_per_field`
Limits the number of evidence snippets per feature to maintain conciseness.

---

### 5.4 `section_routing`
Defines which application sections were searched for each feature, in priority order.

**Purpose:**
- Improves extraction accuracy
- Makes the pipeline explainable and reproducible

---

## 6. Intended Use of the File

This file is designed to:
- Serve as an interpretable feature layer for modelling
- Support error analysis and ablation studies
- Be cited directly in methodology appendices

It is **not** a scoring or ranking output.

---

## 7. Summary

`gts_features.json` is a structured, evidence-backed representation of qualitative application content, bridging unstructured text and quantitative analysis while preserving transparency and auditability.

