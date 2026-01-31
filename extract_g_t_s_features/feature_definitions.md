# Feature Definitions (General / Training & Development / Sites & Support)

This document defines **each extracted feature**, what it represents conceptually, and how it relates to the assessment criteria. These features are **evidence-based signals** derived from the application text, not final scores or judgements.

---

## 1. General

These features capture whether the application demonstrates a coherent **career-development rationale**, beyond describing a standalone research project.

### 1.1 `why_this_award_explicit`
**What it represents:**
Whether the applicant explicitly explains *why this specific award* (e.g. a career development or fellowship-style award) is needed, rather than treating it as generic project funding.

**Interpretation:**
- `true`: The text clearly frames the award as a necessary career step.
- `false`: The text discusses the project but does not justify the award itself.
- `null`: The award rationale is not discussed at all.

---

### 1.2 `why_now_justified`
**What it represents:**
Whether the applicant explains *why this is the right time* in their career or research trajectory to receive the award.

**Interpretation:**
- `true`: Clear timing logic (career stage, transition point, readiness).
- `false`: Timing is mentioned but not justified.
- `null`: No discussion of timing.

---

### 1.3 `career_impact_described`
**What it represents:**
Whether the applicant describes how securing the award would affect **their own career development**, not just the research field or beneficiaries.

**Interpretation:**
- `true`: Explicit career outcomes (independence, progression, capability building).
- `false`: Impact is described only in terms of societal or research outcomes.
- `null`: Career impact is not addressed.

---

### 1.4 `career_trajectory_clear`
**What it represents:**
Whether the application articulates a **clear long-term research vision or career trajectory** for the applicant.

**Interpretation:**
- `true`: Long-term direction is clearly stated.
- `false`: Future work is mentioned, but without a coherent career narrative.
- `null`: No forward-looking career vision.

---

### 1.5 `partnership_development_mentioned`
**What it represents:**
Whether the applicant discusses developing or strengthening research partnerships (e.g. NHS, public health, social care, charities, industry).

**Interpretation:**
- `true`: Active partnership development is described.
- `false`: Organisations are mentioned but without partnership development.
- `null`: No partnerships discussed.

---

## 2. Training and Development

These features capture the **structure, relevance, and purposefulness** of the applicant’s training and development plan.

### 2.1 `training_plan_present`
**What it represents:**
Whether the application contains a concrete description of training or development activities.

**Interpretation:**
- `true`: Specific training activities are described.
- `false`: Training is mentioned only vaguely.
- `null`: No training discussion.

---

### 2.2 `training_timeline_present`
**What it represents:**
Whether training activities are embedded in a **structured timeline or sequence**.

**Interpretation:**
- `true`: Training is linked to phases, years, or stages.
- `false`: Training is described but without timing.
- `null`: No timeline information.

---

### 2.3 `skill_gaps_identified`
**What it represents:**
Whether the applicant explicitly identifies **their own skill gaps or training needs**.

**Interpretation:**
- `true`: Clear acknowledgment of skills to be developed.
- `false`: Training is described without reference to personal gaps.
- `null`: No discussion of skills or gaps.

---

### 2.4 `training_linked_to_project_tasks`
**What it represents:**
Whether training activities are explicitly linked to **specific project tasks or methods**.

**Interpretation:**
- `true`: Training enables defined project components.
- `false`: Training is generic and not task-linked.
- `null`: No training–task linkage.

---

### 2.5 `training_linked_to_career_goals`
**What it represents:**
Whether training is framed as contributing to **long-term career goals**, not only the current project.

**Interpretation:**
- `true`: Clear link to future career development.
- `false`: Training framed only as project support.
- `null`: No career linkage.

---

### 2.6 `training_activity_count`
**What it represents:**
A conservative count of distinct training activities mentioned (e.g. courses, workshops, mentoring).

**Interpretation:**
- `0`: No training activities identified.
- `1+`: Number of distinct activity types mentioned.

---

## 3. Sites and Support

These features describe whether the **institutional environment and support structures** are appropriate for delivering the award and supporting the applicant.

### 3.1 `org_track_record_mentioned`
**What it represents:**
Whether the contracting organisation or partners are described as having a relevant **research track record**.

---

### 3.2 `supervisory_roles_defined`
**What it represents:**
Whether supervisor or mentor roles and responsibilities are explicitly defined.

---

### 3.3 `supervision_framework_structured`
**What it represents:**
Whether the application describes a **structured supervision framework** (e.g. meetings, committees).

---

### 3.4 `infrastructure_resources_described`
**What it represents:**
Whether facilities, infrastructure, data access, or organisational resources are described.

---

### 3.5 `inclusive_supportive_culture_mentioned`
**What it represents:**
Whether the organisation is described as fostering an **inclusive, supportive, and integrity-driven research culture**.

---

**Note:** All features are evidence-driven. A positive value is only assigned when verbatim textual evidence is available.

