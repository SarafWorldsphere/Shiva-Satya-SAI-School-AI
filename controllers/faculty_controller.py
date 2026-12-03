import os
import re
import base64
import json
from typing import List, Optional
from sqlalchemy import text
from google.cloud import texttospeech
from google.cloud import speech
from google.api_core.client_options import ClientOptions

from config.ai_config import client, model_name
from config.database import SessionLocal


class FacultyAIController:
    def __init__(self):
        # 1. Voice to Text and Text to Voice Initialization
        gcp_key = os.getenv("GOOGLE_TTS_API_KEY")
        if not gcp_key:
            raise ValueError("GOOGLE_TTS_API_KEY is missing from environment variables.")

        client_options = ClientOptions(api_key=gcp_key)
        self.tts_client = texttospeech.TextToSpeechClient(client_options=client_options)
        self.stt_client = speech.SpeechClient(client_options=client_options)

        # 2. Premium Language mapping for Standard & Neural2 Google TTS voices
        self.advanced_language_map = {
            "english": {"code": "en-IN", "voice": "en-IN-Neural2-B"},
            "hindi": {"code": "hi-IN", "voice": "hi-IN-Neural2-A"},
            "telugu": {"code": "te-IN", "voice": "te-IN-Standard-A"},
            "kannada": {"code": "kn-IN", "voice": "kn-IN-Standard-A"},
            "tamil": {"code": "ta-IN", "voice": "ta-IN-Standard-A"},
            "malayalam": {"code": "ml-IN", "voice": "ml-IN-Standard-A"},
            "bengali": {"code": "bn-IN", "voice": "bn-IN-Standard-A"},
            "marathi": {"code": "mr-IN", "voice": "mr-IN-Standard-A"},
            "oriya": {"code": "or-IN", "voice": "or-IN-Standard-A"},
            "gujarati": {"code": "gu-IN", "voice": "gu-IN-Standard-A"},
            "gujrati": {"code": "gu-IN", "voice": "gu-IN-Standard-A"}
        }

    def _get_voice_config(self, language_name: str) -> dict:
        lang_lower = language_name.lower().strip() if language_name else "english"
        return self.advanced_language_map.get(lang_lower, {"code": "en-IN", "voice": "en-IN-Neural2-A"})

    # --- PYTHON MATH HELPER FOR DYNAMIC MARKS BREAKDOWN ---
    def _calculate_mixed_distribution(self, total_marks: int) -> dict:
        """Calculates exact question counts mathematically matching the total marks requested."""
        # Exact mapping for 50 Marks (Yields exactly 25 questions total)
        if total_marks == 50:
            return {
                "mcq": 5,               # 5 x 1m = 5
                "true_false": 5,        # 5 x 1m = 5
                "fill_in_the_blank": 5, # 5 x 1m = 5
                "short_answer": 5,      # 5 x 2m = 10
                "long_answer": 5        # 5 x 5m = 25
            }                           # Total  = 50

        # Exact mapping for 30 Marks (Yields exactly 21 questions total)
        elif total_marks == 30:
            return {
                "mcq": 5,               # 5 x 1m = 5
                "true_false": 5,        # 5 x 1m = 5
                "fill_in_the_blank": 5, # 5 x 1m = 5
                "short_answer": 5,      # 5 x 2m = 10
                "long_answer": 1        # 1 x 5m = 5
            }                           # Total  = 30

        # Exact mapping for 20 Marks (Yields exactly 15 questions total)
        elif total_marks == 20:
            return {
                "mcq": 4,               # 4 x 1m = 4
                "true_false": 3,        # 3 x 1m = 3
                "fill_in_the_blank": 3, # 3 x 1m = 3
                "short_answer": 5,      # 5 x 2m = 10
                "long_answer": 0        # 0 x 5m = 0
            }                           # Total  = 20

        # Dynamic calculation for any other odd marks (e.g., 40, 100)
        dist = {"mcq": 0, "true_false": 0, "fill_in_the_blank": 0, "short_answer": 0, "long_answer": 0}
        remaining = total_marks

        # Allocate Long Answers (5 marks each)
        if remaining >= 15:
            long_c = int(remaining * 0.4) // 5
            dist["long_answer"] = long_c
            remaining -= (long_c * 5)

        # Allocate Short Answers (2 marks each)
        if remaining >= 6:
            short_c = int(remaining * 0.4) // 2
            dist["short_answer"] = short_c
            remaining -= (short_c * 2)

        # Distribute remaining points equally among 1-mark questions
        cycle = ["mcq", "true_false", "fill_in_the_blank"]
        idx = 0
        while remaining > 0:
            dist[cycle[idx % 3]] += 1
            remaining -= 1
            idx += 1

        return dist

    # --- SCERT AP (CCE / CBA) BLUEPRINT & SKELETON HELPER ---
    def _is_ap_scert(self, syllabus: str) -> bool:
        s = (syllabus or "").strip().upper()
        return any(token in s for token in ["AP", "SCERT", "ANDHRA", "CCE", "CBA"])

    # --- REAL: Language script translator ---
    def translate_text(self, text: str, target_language: str, user_email: str, client_name: str) -> str:
        prompt = f"Translate to {target_language} (use native script only). Return ONLY the translation. Text: {text}"
        response = client.models.generate_content(model=model_name, contents=prompt)

        db = SessionLocal()
        try:
            log_gemini_usage(db, response, client_name, user_email, "Faculty Dashboard", "Translate Text")
        finally:
            db.close()

        return response.text.strip()

    # --- REAL: Text to Voice ---
    def generate_speech(self, text: str, language: str = "English") -> str:
        voice_config = self._get_voice_config(language)
        synthesis_input = texttospeech.SynthesisInput(text=text)

        voice = texttospeech.VoiceSelectionParams(language_code=voice_config["code"], name=voice_config["voice"])
        audio_config = texttospeech.AudioConfig(audio_encoding=texttospeech.AudioEncoding.MP3, speaking_rate=0.75, sample_rate_hertz=24000)

        response = self.tts_client.synthesize_speech(input=synthesis_input, voice=voice, audio_config=audio_config)
        return base64.b64encode(response.audio_content).decode("utf-8")

    # --- REAL: Voice to Text ---
    def process_audio_to_text(self, audio_bytes: bytes, language: str = "English") -> str:
        voice_config = self._get_voice_config(language)
        audio = speech.RecognitionAudio(content=audio_bytes)

        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.WEBM_OPUS,
            language_code=voice_config["code"]
        )

        response = self.stt_client.recognize(config=config, audio=audio)
        if not response.results:
            return ""

        return " ".join([result.alternatives[0].transcript for result in response.results])

    # --- REAL: Audio language translator ---
    def audio_language_translator(self, audio_bytes: bytes, source_language: str, target_language: str, user_email: str, client_name: str) -> dict:
        original_text = self.process_audio_to_text(audio_bytes, source_language)
        if not original_text.strip():
            return {"original_text": "", "translated_text": "Please provide valid audio to translate.", "audio_base64": ""}

        translated_text = self.translate_text(original_text, target_language, user_email, client_name)
        translated_audio_base64 = self.generate_speech(translated_text, target_language)
        return {"original_text": original_text, "translated_text": translated_text, "audio_base64": translated_audio_base64}

    # --- Core Faculty Specific AI Methods ---
    # lesson planner

    def _strip_latex_dollars(self, text: str) -> str:
        """Removes LaTeX $ delimiters and common LaTeX tokens from plain-text lesson plans."""
        if not text:
            return text
        cleaned = text.replace("$", "")
        cleaned = re.sub(r"\\text\{([^}]*)\}", r"\1", cleaned)
        replacements = {
            r"\times": "x",
            r"\cdot": "·",
            r"\implies": "->",
            r"\Rightarrow": "->",
            r"\rightarrow": "->",
            r"\leq": "<=",
            r"\geq": ">=",
            r"\neq": "!=",
        }
        for old, new in replacements.items():
            cleaned = cleaned.replace(old, new)
        return cleaned.strip()

    def generate_teaching_material(
        self,
        topic: str,
        grade_level: str,
        user_email: str,
        client_name: str,
        syllabus: str = "CBSE",
        textbook_content: str = "",
        teacher_name: str = "Not specified",
        designation: str = "Teacher",
        section: str = "Not specified",
        subject: str = "Not specified",
        no_of_periods: str = "Not specified",
        date_of_commencement: str = "Not specified",
        expected_completion: str = "Not specified",
        actual_completion: str = "Not specified",
        language: str = "English",
        chapter_id: Optional[int] = None,
        plan_id: Optional[int] = None,
        class_id: Optional[int] = None,
        subject_id: Optional[int] = None,
        teacher_id: Optional[str] = None,
        target_end_date: Optional[str] = None,
        planned_periods: Optional[int] = None,
    ) -> dict:
        from datetime import date, datetime, timedelta

        def _parse_iso_date(val: Optional[str]):
            if not val or not str(val).strip():
                return None
            raw = str(val).strip()[:10]
            for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y"):
                try:
                    return datetime.strptime(raw, fmt).date()
                except ValueError:
                    continue
            return None

        board_label = syllabus.strip() if syllabus and syllabus.strip() else "CBSE"
        lang_label = language.strip() if language and language.strip() else "English"
        clean_client = client_name.strip() if client_name and client_name.strip() else "SSS"

        periods_val = planned_periods if planned_periods is not None else no_of_periods
        periods_str = str(periods_val).strip() if periods_val not in (None, "") else "Not specified"
        try:
            periods_int = max(1, int(str(periods_str).strip()))
        except ValueError:
            periods_int = 6

        today_date = date.today()
        start_dt = _parse_iso_date(date_of_commencement) or today_date
        if start_dt < today_date:
            start_dt = today_date
        commencement_str = start_dt.isoformat()

        raw_end = target_end_date if (target_end_date and str(target_end_date).strip()) else expected_completion
        end_dt = _parse_iso_date(raw_end)
        min_end_dt = start_dt + timedelta(days=max(1, periods_int))
        if end_dt is None or end_dt < start_dt:
            end_dt = min_end_dt
        completion_str = end_dt.isoformat()

        actual_str = actual_completion.strip() if actual_completion and actual_completion.strip() else "Not specified"

        content_block = (
            f'You MUST base your entire lesson plan STRICTLY on the following textbook content:\n"""\n{textbook_content}\n"""'
            if textbook_content and textbook_content.strip()
            else f'Align strictly with the official {board_label} curriculum standards and textbook scope for Class {grade_level} {subject}.'
        )
        lang_instruction = (
            f"6. Write ALL lesson plan content (objectives, outcomes, methodology, TLM, activities, assessment, homework) in {lang_label} using native script where applicable while keeping the required section labels clear."
            if lang_label.lower() != "english"
            else "6. Write the lesson plan in clear English."
        )

        prompt = f"""
You are an expert, highly experienced school teacher following the {board_label} syllabus. Your task is to write a comprehensive and deeply detailed lesson plan for the single current topic "{topic}".
{content_block}

CRITICAL INSTRUCTIONS:
1. Act like a real teacher planning a detailed, practical lesson aligned with {board_label} pedagogical guidelines. NO generic filler. Write exact teaching strategies, specific real-world examples, and precise questions you will ask.
2. Focus strictly on the single current topic "{topic}". Do not drift into unrelated chapters or untaught topics.
3. Return ONLY valid JSON (no markdown code fences like ```json) with keys:
   - "lesson_plan": string formatted EXACTLY matching the lesson plan structure below (no extra headings or JSON inside this string).
   - "sub_topics": list of 4 to 8 clear sub-topic titles for "{topic}" used for daily marking progress tracking.
   - "suggested_activities": list of up to 10 concrete classroom activity names/descriptions for "{topic}" so teachers can select only the activities they conduct.
4. NEVER use dollar signs ($) or LaTeX syntax (such as $...$, \\times, \\implies, or \\text{{...}}). Write math expressions in plain text (for example: 10a + b, AB x 3 = CAB, 73 - 37 = 36, ->).
5. Fill in the bracketed areas with deep, faculty-level detail.
{lang_instruction}

LESSON PLAN FORMAT FOR "lesson_plan":
{teacher_name}
LESSON PLAN

Name of the teacher: {teacher_name}
Designation: {designation}
Syllabus / Board: {board_label}
Class & Section: {grade_level} {section}
Subject: {subject}
Chapter/Topic: {topic}
No. Of Periods: {periods_str}
Date of Commencement: {commencement_str}
Expected date of completion: {completion_str}
Actual date of completion: {actual_str}

Learning objectives:
[Write 3-4 specific, measurable objectives using action verbs aligned with {board_label} standards. E.g., "Students will be able to calculate...", "Students will identify..."]

Learning outcomes:
[Write 3-4 specific outcomes detailing exactly what students will demonstrate by the end of the lesson.]

Methodology:
[Provide a detailed, step-by-step teaching method. E.g., "1. Hook: Start by showing... 2. Direct Instruction: Explain the concept using [specific analogy]. 3. Guided Practice: Solve problem X together..."]

TLM:
[List specific Teaching Learning Materials. E.g., "Textbook page X, Smartboard presentation on Y, physical props like Z"]

Activities:
[Detail 1-2 specific classroom activities. E.g., "Think-Pair-Share: Students will pair up to solve...", or "Group Activity: Groups of 4 will analyze..."]

Assessment:
[List 2-3 exact questions you will ask to check understanding, or describe a specific exit ticket task.]

Home Work:
[Give a specific, actionable homework assignment related to the exact topic "{topic}".]

Sign. of the Teacher                                        Sign. of the Dean.
"""

        response = client.models.generate_content(model=model_name, contents=prompt)

        db = SessionLocal()
        try:
            log_gemini_usage(db, response, clean_client, user_email, "Faculty Dashboard", "Generate Lesson Plan")
        finally:
            db.close()

        raw_text = (response.text or "").strip()
        cleaned_json = raw_text.replace("```json", "").replace("```", "").strip()
        start_idx = cleaned_json.find("{")
        end_idx = cleaned_json.rfind("}")

        lesson_plan_text = ""
        sub_topics: List[str] = []
        suggested_activities: List[str] = []

        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            try:
                parsed = json.loads(cleaned_json[start_idx : end_idx + 1])
                if isinstance(parsed, dict):
                    lesson_plan_text = str(parsed.get("lesson_plan") or "").strip()
                    if isinstance(parsed.get("sub_topics"), list):
                        sub_topics = [
                            self._strip_latex_dollars(str(x).strip())
                            for x in parsed["sub_topics"]
                            if str(x).strip()
                        ]
                    if isinstance(parsed.get("suggested_activities"), list):
                        suggested_activities = [
                            self._strip_latex_dollars(str(x).strip())
                            for x in parsed["suggested_activities"]
                            if str(x).strip()
                        ][:10]
            except Exception:
                lesson_plan_text = ""

        if not lesson_plan_text:
            lesson_plan_text = raw_text.replace("```text", "").replace("```", "").strip()

        formatted_plan = self._strip_latex_dollars(lesson_plan_text)

        if not sub_topics:
            sub_topics = [f"{topic} - Part {i + 1}" for i in range(min(periods_int, 6))]
        if not suggested_activities:
            suggested_activities = [
                f"Guided discussion & concept check on {sub_t}" for sub_t in sub_topics[:10]
            ]

        plan_data = {
            "chapter_id": chapter_id,
            "plan_id": plan_id,
            "class_id": class_id,
            "subject_id": subject_id,
            "teacher_id": teacher_id,
            "topic": topic,
            "subject": subject,
            "grade_level": grade_level,
            "section": section,
            "syllabus": board_label,
            "language": lang_label,
            "no_of_periods": periods_int,
            "date_of_commencement": commencement_str,
            "expected_completion": completion_str,
            "actual_completion": actual_str,
            "sub_topics": sub_topics,
            "suggested_activities": suggested_activities,
            "lesson_plan_text": formatted_plan,
        }

        return {
            "lesson_plan": formatted_plan,
            "sub_topics": sub_topics,
            "suggested_activities": suggested_activities,
            "plan_data": plan_data,
        }

    # --- ACADEMIC SUBJECT PLANNER (CLASS 1 TO 12 - 4 EXAM MILESTONE GRID) ---

    def generate_academic_planner(
        self,
        grade_level: str,
        subject: str,
        chapters: Optional[List[str]] = None,
        total_chapters: int = 12,
        syllabus: str = "CBSE",
        academic_year: str = "2026-27",
        total_teaching_periods: int = 120,
        exam_config: Optional[List[dict]] = None,
        user_email: str = "",
        client_name: str = "SSS"
    ) -> dict:
        """
        Generates a 4-column Academic Subject Planner (Module/Term | Course Contents | Contact Periods | Mapped LO & Exam Pattern)
        for Classes 1 to 12 across the 4 school assessment milestones (20%, 50%, 70%, 100%).
        """
        board_label = syllabus.strip() if syllabus and syllabus.strip() else "CBSE"
        clean_chapters = [c.strip() for c in (chapters or []) if isinstance(c, str) and c.strip()]
        num_chapters = len(clean_chapters) if clean_chapters else max(4, int(total_chapters or 12))

        # Default 4-exam school structure if custom exam_config is not passed
        milestones = exam_config if (isinstance(exam_config, list) and len(exam_config) > 0) else [
            {"term_no": 1, "exam_name": "Sessional Exam 1", "cumulative_percent": 20, "marks": "20-30 Marks", "lo_code": "LO1"},
            {"term_no": 2, "exam_name": "Half-Yearly Exam", "cumulative_percent": 50, "marks": "50-70 Marks", "lo_code": "LO2"},
            {"term_no": 3, "exam_name": "Sessional Exam 2", "cumulative_percent": 70, "marks": "20-30 Marks", "lo_code": "LO3"},
            {"term_no": 4, "exam_name": "Annual Examination", "cumulative_percent": 100, "marks": "70 Marks", "lo_code": "LO4"},
        ]

        # Deterministic cumulative chapter slicing (e.g., 12 chapters -> 2, 6, 8, 12)
        chapter_labels = (
            clean_chapters
            if clean_chapters
            else [f"Chapter {i}" for i in range(1, num_chapters + 1)]
        )

        partition_plan = []
        prev_end = 0
        for idx, m in enumerate(milestones):
            pct = int(m.get("cumulative_percent", 100))
            if idx == len(milestones) - 1 or pct >= 100:
                end_idx = num_chapters
            else:
                end_idx = max(prev_end + 1, round((pct / 100.0) * num_chapters))
                end_idx = min(end_idx, num_chapters)

            newly_added = chapter_labels[prev_end:end_idx]
            cumulative_list = chapter_labels[:end_idx]
            weight_share = max(0.1, (end_idx - prev_end) / float(num_chapters))
            periods_allocated = max(4, round(total_teaching_periods * weight_share))

            partition_plan.append({
                "module_no": m.get("term_no", idx + 1),
                "exam_name": m.get("exam_name", f"Term {idx + 1}"),
                "cumulative_percent": pct,
                "marks": m.get("marks", "30 Marks"),
                "newly_taught_chapters": newly_added,
                "cumulative_exam_chapters": cumulative_list,
                "contact_periods": periods_allocated,
                "mapped_lo": m.get("lo_code", f"LO{idx + 1}")
            })
            prev_end = end_idx

        chapter_source_note = (
            f"Use the exact chapter titles provided: {json.dumps(clean_chapters)}."
            if clean_chapters
            else f"Use the standard official {board_label} textbook chapter titles and detailed sub-topics for {grade_level} {subject} (total {num_chapters} chapters)."
        )

        prompt = f"""
        You are an expert K-12 Academic Curriculum Planner for Indian schools ({board_label} Board).
        Generate a complete, structured Subject-Wise Academic Planner for:
- Class / Grade: {grade_level}
- Subject: {subject}
- Syllabus / Board: {board_label}
- Academic Year: {academic_year}
- Total Chapters: {num_chapters}
- Total Teaching Periods: {total_teaching_periods}

        {chapter_source_note}

        PRE-CALCULATED 4-EXAM CUMULATIVE SYLLABUS PARTITION (FOLLOW STRICTLY):
        {json.dumps(partition_plan, indent=2)}

        INSTRUCTIONS:
1. Create one structured row/module per exam milestone (Modules 1 to {len(partition_plan)}).
2. Under "course_contents", list every newly taught chapter for that module along with its comma-separated key sub-topics and concepts (formatted cleanly like an official university/school syllabus table), followed by a clear note stating the cumulative syllabus scope for the exam (e.g., "Exam Scope (50% Cumulative): Chapters 1 to 6").
3. Under "contact_periods", format as "<number> Periods" (matching the pre-calculated periods).
4. Under "mapped_outcome", specify the Learning Outcome code (LO1–LO4), exam name, syllabus percentage, marks weightage, and a concise 1-line competency outcome.
5. Also provide 3–4 standard textbook/reference readings under "suggested_readings".
6. Return ONLY valid JSON matching the exact schema below. Do NOT include markdown backticks.

        REQUIRED JSON SCHEMA:
        {{
          "header": {{
            "school_board": "{board_label}",
            "academic_year": "{academic_year}",
            "class_level": "{grade_level}",
            "subject": "{subject}",
            "total_chapters": {num_chapters},
            "total_periods": {total_teaching_periods}
          }},
          "columns": [
            "Module / Exam Term",
            "Course Contents (Chapters & Sub-Topics)",
            "Contact Periods",
            "Mapped LO & Exam Blueprint"
          ],
          "modules": [
            {{
              "module_no": 1,
              "exam_name": "Sessional Exam 1",
              "cumulative_percent": 20,
              "marks": "20-30 Marks",
              "newly_taught_chapters": ["Chapter 1...", "Chapter 2..."],
              "cumulative_exam_chapters": ["Chapter 1...", "Chapter 2..."],
              "course_contents": "Unit 1 — Chapter Title: Sub-topic 1, Sub-topic 2, Sub-topic 3...\\nUnit 2 — Chapter Title: Sub-topic 1, Sub-topic 2...\\n[Exam Scope: 20% Cumulative Syllabus — Chapters 1 to 2]",
              "contact_periods": "20 Periods",
              "mapped_lo": "LO1",
              "mapped_outcome_details": "LO1 | Sessional Exam 1 (20-30 Marks, 20% Syllabus): Foundational conceptual understanding and recall."
            }}
          ],
          "suggested_readings": [
            "Official {board_label} {grade_level} {subject} Textbook",
            "Exemplar Problems & Lab/Activity Manual for {grade_level} {subject}"
          ]
        }}
        """

        response = client.models.generate_content(model=model_name, contents=prompt)

        db = SessionLocal()
        try:
            log_gemini_usage(
                db,
                response,
                client_name,
                user_email,
                "Faculty Dashboard",
                f"Generate Academic Subject Planner ({grade_level} {subject})"
            )
        finally:
            db.close()

        cleaned = response.text.replace("```json", "").replace("```", "").strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1:
            cleaned = cleaned[start : end + 1]

        return json.loads(cleaned)

    def _resolve_ap_blueprint(self, assessment_type: str, total_marks: float, grade_level: str) -> dict:
        """
        Resolves exam blueprints for:
        - Weekly Test: 10 marks (1 chapter)
        - Class Test (CT): 12.5 marks (1-2 chapters)
        - Periodic Test (PT-1..PT-4 / PT): 50 marks
        - Formative Assessment (FA): 35 marks written
        - Term Exam / Summative Assessment (SA / SA1 / SA2): 80 marks (full syllabus for Term)
        - Slip Test: informal check
        """
        kind = (assessment_type or "").strip().upper()
        grade_clean = str(grade_level or "").strip().lower()
        is_class_8 = "8" in grade_clean

        if "WEEKLY" in kind:
            return {
                "assessment_type": "WEEKLY_TEST",
                "duration": "30 Mins",
                "marks": 10,
                "full_syllabus": False,
                "sections": [
                    {"section": "Section A (Multiple Choice Questions)", "part": "Written (10M)", "q_type": "mcq", "count": 5, "marks_each": 1, "has_internal_choice": False, "omr_eligible": False},
                    {"section": "Section B (Short Answer Questions)", "part": "Written (10M)", "q_type": "short_answer", "count": 2, "marks_each": 2, "has_internal_choice": False, "omr_eligible": False},
                    {"section": "Section C (Descriptive Answer)", "part": "Written (10M)", "q_type": "long_answer", "count": 1, "marks_each": 1, "has_internal_choice": False, "omr_eligible": False},
                ]
            }

        if kind in {"CT", "CLASS_TEST", "CLASS TEST"} or "CLASS TEST" in kind:
            return {
                "assessment_type": "CLASS_TEST",
                "duration": "45 Mins",
                "marks": 12.5,
                "fractional_marks_note": "Class Test (CT) carries 12.5 marks total.",
                "full_syllabus": False,
                "sections": [
                    {"section": "Section A (Multiple Choice Questions)", "part": "Written (12.5M)", "q_type": "mcq", "count": 5, "marks_each": 1, "has_internal_choice": False, "omr_eligible": False},
                    {"section": "Section B (Short Answer Questions)", "part": "Written (12.5M)", "q_type": "short_answer", "count": 3, "marks_each": 2, "has_internal_choice": False, "omr_eligible": False},
                    {"section": "Section C (Descriptive Question — 1.5m weight)", "part": "Written (12.5M)", "q_type": "long_answer", "count": 1, "marks_each": 1.5, "has_internal_choice": False, "omr_eligible": False},
                ]
            }

        if kind in {"PT", "PT1", "PT2", "PT3", "PT4", "PT-1", "PT-2", "PT-3", "PT-4", "PERIODIC", "PERIODIC_TEST"} or kind.startswith("PT"):
            pt_label = kind if kind else "PT-1"
            return {
                "assessment_type": f"PERIODIC_TEST ({pt_label})",
                "duration": "1 Hr 30 Mins",
                "marks": 50,
                "full_syllabus": False,
                "sections": [
                    {"section": "Section A (Multiple Choice Questions)", "part": "Written (50M)", "q_type": "mcq", "count": 10, "marks_each": 1, "has_internal_choice": False, "omr_eligible": False},
                    {"section": "Section B (Short Answer Questions)", "part": "Written (50M)", "q_type": "short_answer", "count": 5, "marks_each": 2, "has_internal_choice": False, "omr_eligible": False},
                    {"section": "Section C (Long Answer Questions)", "part": "Written (50M)", "q_type": "long_answer", "count": 6, "marks_each": 5, "has_internal_choice": True, "omr_eligible": False},
                ]
            }

        if "SLIP" in kind:
            return {
                "assessment_type": "SLIP_TEST",
                "duration": "1 Period (40 Mins)",
                "marks": max(5, total_marks),
                "cce_breakdown": {
                    "written_slip_test": max(5, total_marks),
                    "mode": "Informal lesson-ending check (3-5 competency questions)"
                },
                "sections": [
                    {
                        "section": "Slip Test",
                        "part": "Lesson-Ending Check",
                        "q_type": "short_answer",
                        "count": 4,
                        "marks_each": max(1, max(5, total_marks) // 4),
                        "has_internal_choice": False,
                        "omr_eligible": False
                    }
                ]
            }

        if "TERM" in kind or kind in ["SA1", "SA2", "SA", "SUMMATIVE", "HALF-YEARLY", "ANNUAL", "CBA-3"] or total_marks >= 60:
            is_term = "TERM" in kind
            sa_label = (
                "TERM_EXAM (Full Syllabus — 80 Marks)"
                if is_term
                else ("SA2 / CBA-3 (Annual Exam)" if kind in ["SA2", "ANNUAL", "CBA-3"] else "SA1 (Summative Assessment 1 — Half-Yearly)")
            )
            return {
                "assessment_type": sa_label,
                "duration": "2 Hrs 45 Mins to 3 Hrs",
                "marks": 80,
                "full_syllabus": True if is_term else False,
                "cce_breakdown": {
                    "part_a_descriptive": 60,
                    "part_b_objective_mcq": 20,
                    "final_grading_formula": "20% FA average + 80% SA/Term written exam (100 total)"
                },
                "sections": [
                    {"section": "Part B — Objective (MCQs)", "part": "Part B", "q_type": "mcq", "count": 20, "marks_each": 1, "has_internal_choice": False, "omr_eligible": True},
                    {"section": "Part A — Section I (Very Short Answer)", "part": "Part A", "q_type": "very_short_answer", "count": 6, "marks_each": 2, "has_internal_choice": False, "omr_eligible": False},
                    {"section": "Part A — Section II (Short Answer)", "part": "Part A", "q_type": "short_answer", "count": 6, "marks_each": 4, "has_internal_choice": False, "omr_eligible": False},
                    {"section": "Part A — Section III (Essay / Long Answer)", "part": "Part A", "q_type": "long_answer", "count": 3, "marks_each": 8, "has_internal_choice": True, "omr_eligible": False},
                ]
            }

        fa_label = kind if kind else "FA1 / CBA-1 (Formative Assessment)"
        return {
            "assessment_type": fa_label,
            "duration": "1 Hr 15 Mins (Written Test)",
            "marks": 35,
            "full_syllabus": False,
            "cce_breakdown": {
                "written_test_cba": 35,
                "childrens_participation_reflection": 5,
                "written_work_notebook": 5,
                "project_work": 5,
                "total_fa_marks": 50,
                "scaled_to_term_weightage": 20
            },
            "sections": [
                {"section": "Section A (Multiple Choice Questions)", "part": "Written (35M)", "q_type": "mcq", "count": 15, "marks_each": 1, "has_internal_choice": False, "omr_eligible": False},
                {"section": "Section B (Very Short Answer Questions)", "part": "Written (35M)", "q_type": "very_short_answer", "count": 2, "marks_each": 2, "has_internal_choice": False, "omr_eligible": False},
                {"section": "Section C (Short Answer Questions)", "part": "Written (35M)", "q_type": "short_answer", "count": 2, "marks_each": 4, "has_internal_choice": False, "omr_eligible": False},
                {"section": "Section D (Essay / Long Answer Question)", "part": "Written (35M)", "q_type": "long_answer", "count": 1, "marks_each": 8, "has_internal_choice": True, "omr_eligible": False},
            ]
        }

    def _build_ap_skeleton_and_marks(self, assessment_type: str, total_marks: float, grade_level: str):
        bp = self._resolve_ap_blueprint(assessment_type, total_marks, grade_level)
        skeleton = []
        q_num = 1

        for sec in bp["sections"]:
            for _ in range(sec["count"]):
                marks_each = sec["marks_each"]
                q_type = sec["q_type"]
                item = {
                    "q_num": q_num,
                    "section": sec["section"],
                    "part": sec["part"],
                    "type": q_type,
                    "question": "[FILL_IN_QUESTION]",
                    "marks": marks_each,
                    "internal_choice": sec["has_internal_choice"],
                }
                if q_type == "mcq":
                    item["options"] = ["(A) Option 1", "(B) Option 2", "(C) Option 3", "(D) Option 4"]
                    item["answer"] = "[FILL_IN_ANSWER]"
                elif q_type == "very_short_answer":
                    item["max_characters"] = 180
                    item["expected_answer"] = "[FILL_IN_ANSWER]"
                elif q_type == "short_answer":
                    item["max_characters"] = 400
                    item["expected_answer"] = "[FILL_IN_ANSWER]"
                else:
                    item["max_characters"] = 2000
                    item["expected_answer"] = "[FILL_IN_ANSWER]"
                skeleton.append(item)
                q_num += 1

        target_bp_marks = bp["marks"]
        return skeleton, target_bp_marks, bp

    def _is_valid_exam_question(self, q: dict) -> bool:
        if not isinstance(q, dict):
            return False
        q_text = str(q.get("question") or "").strip()
        if not q_text or "[FILL_IN_" in q_text or q_text in {"...", "-"}:
            return False
        q_type = str(q.get("type") or "").strip().lower()
        if q_type == "mcq":
            opts = q.get("options")
            ans = str(q.get("answer") or q.get("expected_answer") or "").strip()
            if not isinstance(opts, list) or len(opts) < 4:
                return False
            if any((not str(o).strip()) or ("[FILL_IN_" in str(o)) for o in opts[:4]):
                return False
            if not ans or "[FILL_IN_" in ans:
                return False
        elif q_type == "true_false":
            ans = str(q.get("answer") or q.get("expected_answer") or "").strip()
            if not ans or "[FILL_IN_" in ans:
                return False
        else:
            ans = str(q.get("expected_answer") or q.get("answer") or "").strip()
            if not ans or "[FILL_IN_" in ans:
                return False
        return True

    def _generate_exam_batch(
        self,
        board_label: str,
        lang_label: str,
        subject_label: str,
        difficulty: str,
        topics_display: str,
        covered_topics: List[str],
        scoping_instruction: str,
        extra_metadata_block: str,
        batch_items: List[dict],
        clean_client: str,
        user_email: str,
        usage_label: str
    ) -> list:
        count = len(batch_items)
        prompt = f"""
        Act as an expert {board_label} school exam setter for the subject '{subject_label}'.
        Create {count} {difficulty} exam questions strictly in '{subject_label}' covering: '{topics_display}'.
        {scoping_instruction}
        {extra_metadata_block}

        CRITICAL ANTI-TRUNCATION INSTRUCTION:
        You MUST complete the following JSON structure EXACTLY as it is provided.
        Replace every "[FILL_IN_...]" placeholder with a real, high-quality question and answer strictly belonging to '{subject_label}'.
        For items with "internal_choice": true, provide a clear "OR" alternative inside the question text or expected answer.
        DO NOT skip, remove, or shorten any part of the array. You must return all {count} items in "questions".

        Return ONLY valid JSON. Do not include markdown blocks.

        {{
            "questions": {json.dumps(batch_items, indent=2)}
        }}
        """

        response = client.models.generate_content(model=model_name, contents=prompt)

        db = SessionLocal()
        try:
            log_gemini_usage(db, response, clean_client, user_email, "Faculty Dashboard", usage_label)
        finally:
            db.close()

        cleaned = response.text.replace("```json", "").replace("```", "").strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

        try:
            parsed = json.loads(cleaned)
            raw_qs = parsed.get("questions", [])
            if isinstance(raw_qs, list):
                return raw_qs
        except Exception:
            pass
        return []

    def generate_question_paper(
        self,
        topic: str = "",
        difficulty: str = "Medium",
        format_type: str = "all",
        num_questions: int = 0,
        user_email: str = "",
        client_name: str = "",
        total_marks: int = 50,
        topics: Optional[List[str]] = None,
        syllabus: str = "CBSE",
        assessment_type: str = "",
        grade_level: str = "",
        subject: str = "",
        language: str = "English"
    ):
        from concurrent.futures import ThreadPoolExecutor

        requested_q_count = int(num_questions or 0)
        actual_marks = float(total_marks) if total_marks else 50
        if actual_marks <= 0:
            actual_marks = 50

        covered_topics = [t.strip() for t in (topics or []) if isinstance(t, str) and t.strip()]
        if not covered_topics and topic and topic.strip():
            covered_topics = [topic.strip()]

        topics_display = ", ".join(covered_topics) if covered_topics else "General Syllabus"
        board_label = syllabus.strip() if syllabus and syllabus.strip() else "CBSE"
        lang_label = language.strip() if language and language.strip() else "English"
        subject_label = subject.strip() if subject and subject.strip() else "General Subject"
        clean_client = client_name.strip() if client_name and client_name.strip() else "SSS"

        kind_upper = (assessment_type or "").strip().upper()
        uses_blueprint = self._is_ap_scert(board_label) or any(
            tok in kind_upper for tok in ["WEEKLY", "CT", "CLASS", "PT", "TERM", "SA", "SLIP"]
        )
        ap_blueprint = None

        if uses_blueprint:
            skeleton, actual_marks, ap_blueprint = self._build_ap_skeleton_and_marks(
                assessment_type=assessment_type,
                total_marks=actual_marks,
                grade_level=grade_level
            )
            format_label = f"Blueprint ({ap_blueprint['assessment_type']})"
            full_syl_note = (
                "- FULL SYLLABUS MODE: Cover the full syllabus/all provided topics comprehensively across sections."
                if ap_blueprint.get("full_syllabus")
                else f"- Covered Topics List: {json.dumps(covered_topics)}\n- STRICT SUBJECT & TOPIC CONSTRAINT: Every question MUST belong strictly to '{subject_label}' and ONLY to the covered topics listed above."
            )
            scoping_instruction = f"""
        SYLLABUS, SUBJECT & ASSESSMENT BLUEPRINT SCOPING ({board_label}):
- Follow the {board_label} assessment standards for Subject: {subject_label}.
- Assessment Type: {ap_blueprint['assessment_type']} | Duration: {ap_blueprint['duration']} | Total Marks: {actual_marks}.
- Grade / Class Context: {grade_level or 'Not specified'} | Subject: {subject_label}.
{full_syl_note}
- Distribute questions evenly across all {len(covered_topics)} covered topic(s).
- Frame every question directly without meta-phrases like "According to the textbook" or "Based on the chapter".
- Output Language: Write all question text, options, and answers in {lang_label} (using native script where applicable). Keep JSON keys in English.
        """
        else:
            scoping_instruction = f"""
        SYLLABUS, SUBJECT & COVERED TOPICS SCOPING ({board_label}):
- Follow the {board_label} exam pattern and curriculum rigor for Subject: {subject_label}.
- Grade / Class Context: {grade_level or 'Not specified'} | Subject: {subject_label}.
- Covered Topics List: {json.dumps(covered_topics)}
- STRICT SUBJECT & TOPIC CONSTRAINT: Every question MUST belong strictly to '{subject_label}' and ONLY to the covered topics listed above. NEVER drift into another subject (for example, do not generate math algebra/equations for English) or untaught topics.
- Distribute questions evenly across all {len(covered_topics)} covered topic(s).
- Frame every question directly without meta-phrases like "According to the textbook" or "Based on the chapter".
- Output Language: Write all question text, options, and answers in {lang_label} (using native script where applicable). Keep JSON keys in English.
        """

            format_clean = str(format_type).lower().strip() if format_type else "all"
            is_mixed_mode = format_clean in [
                "all", "all type", "all types", "mixed", "mixed type", "optional", "", "none"
            ]

            skeleton = []
            q_num = 1
            format_label = "Mixed"

            if requested_q_count > 0:
                count = max(1, min(requested_q_count, 50))
                if "mcq" in format_clean or "quiz" in format_clean:
                    format_label = "MCQ"
                    for i in range(1, count + 1):
                        skeleton.append({
                            "q_num": i,
                            "type": "mcq",
                            "question": "[FILL_IN_QUESTION]",
                            "options": ["[A] Option", "[B] Option", "[C] Option", "[D] Option"],
                            "marks": 1,
                            "answer": "[FILL_IN_ANSWER]"
                        })
                    actual_marks = count
                elif "true" in format_clean or "false" in format_clean or "tf" in format_clean:
                    format_label = "True/False"
                    for i in range(1, count + 1):
                        skeleton.append({
                            "q_num": i,
                            "type": "true_false",
                            "question": "[FILL_IN_QUESTION]",
                            "options": ["True", "False"],
                            "marks": 1,
                            "answer": "[FILL_IN_ANSWER]"
                        })
                    actual_marks = count
                elif "fill" in format_clean or "blank" in format_clean:
                    format_label = "Fill in the Blanks"
                    for i in range(1, count + 1):
                        skeleton.append({
                            "q_num": i,
                            "type": "fill_in_the_blank",
                            "question": "[FILL_IN_QUESTION_WITH_BLANK]",
                            "marks": 1,
                            "answer": "[FILL_IN_ANSWER]"
                        })
                    actual_marks = count
                elif "short" in format_clean:
                    format_label = "Short Answers"
                    for i in range(1, count + 1):
                        skeleton.append({
                            "q_num": i,
                            "type": "short_answer",
                            "question": "[FILL_IN_QUESTION]",
                            "marks": 2,
                            "max_characters": 180,
                            "expected_answer": "[FILL_IN_ANSWER]"
                        })
                    actual_marks = count * 2
                elif "long" in format_clean:
                    format_label = "Long Answers"
                    for i in range(1, count + 1):
                        skeleton.append({
                            "q_num": i,
                            "type": "long_answer",
                            "question": "[FILL_IN_QUESTION]",
                            "marks": 5,
                            "max_characters": 2000,
                            "expected_answer": "[FILL_IN_ANSWER]"
                        })
                    actual_marks = count * 5
                else:
                    format_label = "Mixed"
                    q_types = ["mcq", "true_false", "fill_in_the_blank", "short_answer", "long_answer"]
                    marks_map = {"mcq": 1, "true_false": 1, "fill_in_the_blank": 1, "short_answer": 2, "long_answer": 5}
                    for i in range(1, count + 1):
                        qt = q_types[(i - 1) % len(q_types)]
                        item = {
                            "q_num": i,
                            "type": qt,
                            "question": "[FILL_IN_QUESTION]",
                            "marks": marks_map[qt],
                        }
                        if qt == "mcq":
                            item["options"] = ["[A] Option", "[B] Option", "[C] Option", "[D] Option"]
                            item["answer"] = "[FILL_IN_ANSWER]"
                        elif qt == "true_false":
                            item["options"] = ["True", "False"]
                            item["answer"] = "[FILL_IN_ANSWER]"
                        elif qt == "fill_in_the_blank":
                            item["answer"] = "[FILL_IN_ANSWER]"
                        elif qt == "short_answer":
                            item["max_characters"] = 180
                            item["expected_answer"] = "[FILL_IN_ANSWER]"
                        else:
                            item["max_characters"] = 2000
                            item["expected_answer"] = "[FILL_IN_ANSWER]"
                        skeleton.append(item)
                    actual_marks = sum(item["marks"] for item in skeleton)

            elif is_mixed_mode:
                dist = self._calculate_mixed_distribution(int(actual_marks))
                format_label = "Mixed"

                for _ in range(dist["mcq"]):
                    skeleton.append({
                        "q_num": q_num,
                        "type": "mcq",
                        "question": "[FILL_IN_QUESTION]",
                        "options": ["[A] Option", "[B] Option", "[C] Option", "[D] Option"],
                        "marks": 1,
                        "answer": "[FILL_IN_ANSWER]"
                    })
                    q_num += 1
                for _ in range(dist["true_false"]):
                    skeleton.append({
                        "q_num": q_num,
                        "type": "true_false",
                        "question": "[FILL_IN_QUESTION]",
                        "options": ["True", "False"],
                        "marks": 1,
                        "answer": "[FILL_IN_ANSWER]"
                    })
                    q_num += 1
                for _ in range(dist["fill_in_the_blank"]):
                    skeleton.append({
                        "q_num": q_num,
                        "type": "fill_in_the_blank",
                        "question": "[FILL_IN_QUESTION_WITH_BLANK]",
                        "marks": 1,
                        "answer": "[FILL_IN_ANSWER]"
                    })
                    q_num += 1
                for _ in range(dist["short_answer"]):
                    skeleton.append({
                        "q_num": q_num,
                        "type": "short_answer",
                        "question": "[FILL_IN_QUESTION]",
                        "marks": 2,
                        "max_characters": 180,
                        "expected_answer": "[FILL_IN_ANSWER]"
                    })
                    q_num += 1
                for _ in range(dist["long_answer"]):
                    skeleton.append({
                        "q_num": q_num,
                        "type": "long_answer",
                        "question": "[FILL_IN_QUESTION]",
                        "marks": 5,
                        "max_characters": 2000,
                        "expected_answer": "[FILL_IN_ANSWER]"
                    })
                    q_num += 1

            elif "true" in format_clean or "false" in format_clean or "tf" in format_clean:
                count = max(15, int(actual_marks))
                actual_marks = count
                format_label = "True/False"
                for i in range(1, count + 1):
                    skeleton.append({
                        "q_num": i,
                        "type": "true_false",
                        "question": "[FILL_IN_QUESTION]",
                        "options": ["True", "False"],
                        "marks": 1,
                        "answer": "[FILL_IN_ANSWER]"
                    })

            elif "mcq" in format_clean or "quiz" in format_clean:
                count = max(15, int(actual_marks))
                actual_marks = count
                format_label = "MCQ"
                for i in range(1, count + 1):
                    skeleton.append({
                        "q_num": i,
                        "type": "mcq",
                        "question": "[FILL_IN_QUESTION]",
                        "options": ["[A] Option", "[B] Option", "[C] Option", "[D] Option"],
                        "marks": 1,
                        "answer": "[FILL_IN_ANSWER]"
                    })

            elif "short" in format_clean:
                count = max(15, int(actual_marks) // 2)
                actual_marks = count * 2
                format_label = "Short Answers"
                for i in range(1, count + 1):
                    skeleton.append({
                        "q_num": i,
                        "type": "short_answer",
                        "question": "[FILL_IN_QUESTION]",
                        "marks": 2,
                        "max_characters": 180,
                        "expected_answer": "[FILL_IN_ANSWER]"
                    })

            elif "fill" in format_clean or "blank" in format_clean:
                count = max(15, int(actual_marks))
                actual_marks = count
                format_label = "Fill in the Blanks"
                for i in range(1, count + 1):
                    skeleton.append({
                        "q_num": i,
                        "type": "fill_in_the_blank",
                        "question": "[FILL_IN_QUESTION_WITH_BLANK]",
                        "marks": 1,
                        "answer": "[FILL_IN_ANSWER]"
                    })

            elif "long" in format_clean:
                count = max(5, int(actual_marks) // 5)
                actual_marks = count * 5
                format_label = "Long Answers"
                for i in range(1, count + 1):
                    skeleton.append({
                        "q_num": i,
                        "type": "long_answer",
                        "question": "[FILL_IN_QUESTION]",
                        "marks": 5,
                        "max_characters": 2000,
                        "expected_answer": "[FILL_IN_ANSWER]"
                    })

            else:
                dist = self._calculate_mixed_distribution(int(actual_marks))
                format_label = "Mixed"
                for _ in range(dist["mcq"]):
                    skeleton.append({
                        "q_num": q_num,
                        "type": "mcq",
                        "question": "[FILL_IN_QUESTION]",
                        "options": ["[A] Option", "[B] Option", "[C] Option", "[D] Option"],
                        "marks": 1,
                        "answer": "[FILL_IN_ANSWER]"
                    })
                    q_num += 1
                for _ in range(dist["short_answer"]):
                    skeleton.append({
                        "q_num": q_num,
                        "type": "short_answer",
                        "question": "[FILL_IN_QUESTION]",
                        "marks": 2,
                        "max_characters": 180,
                        "expected_answer": "[FILL_IN_ANSWER]"
                    })
                    q_num += 1
                for _ in range(dist["long_answer"]):
                    skeleton.append({
                        "q_num": q_num,
                        "type": "long_answer",
                        "question": "[FILL_IN_QUESTION]",
                        "marks": 5,
                        "max_characters": 2000,
                        "expected_answer": "[FILL_IN_ANSWER]"
                    })
                    q_num += 1

        extra_metadata_block = ""
        if ap_blueprint:
            extra_metadata_block = f"""
        EXAM BLUEPRINT METADATA:
        {json.dumps(ap_blueprint, indent=2)}
        """

        chunk_size = 15
        chunks = [skeleton[i : i + chunk_size] for i in range(0, len(skeleton), chunk_size)]

        def _run_exam_batch(chunk):
            return self._generate_exam_batch(
                board_label=board_label,
                lang_label=lang_label,
                subject_label=subject_label,
                difficulty=difficulty,
                topics_display=topics_display,
                covered_topics=covered_topics,
                scoping_instruction=scoping_instruction,
                extra_metadata_block=extra_metadata_block,
                batch_items=chunk,
                clean_client=clean_client,
                user_email=user_email,
                usage_label=f"Generate Exam ({len(chunk)}Q batch)"
            )

        max_workers = min(4, len(chunks)) if chunks else 1
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            batch_results = list(pool.map(_run_exam_batch, chunks))

        final_questions = []
        for chunk, returned_chunk in zip(chunks, batch_results):
            by_qnum = {
                int(item["q_num"]): item
                for item in returned_chunk
                if isinstance(item, dict) and str(item.get("q_num", "")).isdigit()
            }

            for offset, slot in enumerate(chunk):
                q_num = slot["q_num"]
                candidate = by_qnum.get(q_num)
                if candidate is None and offset < len(returned_chunk) and isinstance(returned_chunk[offset], dict):
                    candidate = returned_chunk[offset]

                if not self._is_valid_exam_question(candidate):
                    retry_list = self._generate_exam_batch(
                        board_label=board_label,
                        lang_label=lang_label,
                        subject_label=subject_label,
                        difficulty=difficulty,
                        topics_display=topics_display,
                        covered_topics=covered_topics,
                        scoping_instruction=scoping_instruction,
                        extra_metadata_block=extra_metadata_block,
                        batch_items=[slot],
                        clean_client=clean_client,
                        user_email=user_email,
                        usage_label=f"Retry Blank Exam Question Q{q_num}"
                    )
                    candidate = retry_list[0] if retry_list and isinstance(retry_list[0], dict) else None

                merged = dict(slot)
                if self._is_valid_exam_question(candidate):
                    merged["question"] = str(candidate["question"]).strip()
                    if "options" in merged and isinstance(candidate.get("options"), list) and len(candidate["options"]) >= 4:
                        merged["options"] = [str(o).strip() for o in candidate["options"][:4]]
                    if "answer" in merged:
                        merged["answer"] = str(candidate.get("answer") or candidate.get("expected_answer") or "").strip()
                    if "expected_answer" in merged:
                        merged["expected_answer"] = str(candidate.get("expected_answer") or candidate.get("answer") or "").strip()
                else:
                    topic_ref = covered_topics[(q_num - 1) % len(covered_topics)] if covered_topics else subject_label
                    merged["question"] = f"In {subject_label}, explain a key {difficulty.lower()} concept from {topic_ref} ({board_label})."
                    if "options" in merged:
                        if merged.get("type") == "true_false":
                            merged["options"] = ["True", "False"]
                            merged["answer"] = "True"
                        else:
                            merged["options"] = [
                                f"(A) Core {subject_label} concept in {topic_ref}",
                                f"(B) Unrelated concept outside {topic_ref}",
                                f"(C) Incorrect rule application",
                                f"(D) None of the above"
                            ]
                            merged["answer"] = f"(A) Core {subject_label} concept in {topic_ref}"
                    if "expected_answer" in merged:
                        merged["expected_answer"] = f"Key {subject_label} explanation for {topic_ref} under {board_label}."
                    if "answer" in merged and "options" not in merged:
                        merged["answer"] = f"Answer for {topic_ref} ({subject_label})"

                final_questions.append(merged)

        if ap_blueprint:
            actual_marks = ap_blueprint["marks"]
        else:
            actual_marks = sum(float(item.get("marks", 0)) for item in final_questions)

        parsed = {
            "topic": topics_display,
            "topics": covered_topics,
            "syllabus": board_label,
            "subject": subject_label,
            "language": lang_label,
            "difficulty": difficulty,
            "total_marks": actual_marks,
            "format": format_label,
            "questions": final_questions,
        }
        if ap_blueprint:
            parsed["ap_blueprint"] = ap_blueprint

        return json.dumps(parsed)

    def auto_correct_answer(self, question: str, student_answer: str, rubric: str, user_email: str, client_name: str):
        prompt = f"""
        Grade this student answer based on the rubric.
        Question: {question} | Student Answer: {student_answer} | Rubric: {rubric}
        Return ONLY valid JSON format.
        Schema: {{"score": 85, "feedback": "...", "areas_for_improvement": ["...", "..."]}}
        """
        response = client.models.generate_content(model=model_name, contents=prompt)

        db = SessionLocal()
        try:
            log_gemini_usage(db, response, client_name, user_email, "Faculty Dashboard", "Auto Correct")
        finally:
            db.close()

        return response.text.replace("```json", "").replace("```", "").strip()

    def generate_teacher_alert(self, alert_type: str, details: dict, user_email: str, client_name: str):
        prompt = f"Draft a short, professional alert to a teacher regarding {alert_type}. Details: {details}"
        response = client.models.generate_content(model=model_name, contents=prompt)

        db = SessionLocal()
        try:
            log_gemini_usage(db, response, client_name, user_email, "Faculty Dashboard", "Generate Alert")
        finally:
            db.close()

        return response.text.strip()

    def _resolve_evaluation_mode(self, performance_data: dict, scope_description: str, report_type: str = "") -> str:
        """
        Determines whether the evaluation is for an 'individual_student' or 'whole_class'.
        Supports explicit report_type/mode keys or inference from scope_description and payload keys.
        """
        explicit = str(report_type or "").strip().lower()
        if not explicit and isinstance(performance_data, dict):
            explicit = str(
                performance_data.get("report_type")
                or performance_data.get("evaluation_type")
                or performance_data.get("mode")
                or ""
            ).strip().lower()

        if explicit in {"individual", "student", "individual_student", "student_report"}:
            return "individual_student"
        if explicit in {"class", "whole_class", "class_overview", "all_students"}:
            return "whole_class"

        scope_lower = (scope_description or "").lower()
        if any(k in scope_lower for k in ["whole class", "entire class", "class overview", "all students", "class teacher"]):
            return "whole_class"

        if isinstance(performance_data, dict):
            has_student_identity = any(
                performance_data.get(k) for k in ["student_name", "student_id", "roll_number", "student"]
            )
            has_students_list = isinstance(performance_data.get("students"), list) and len(performance_data.get("students")) > 0
            if has_students_list and not has_student_identity:
                return "whole_class"
            if has_student_identity and not has_students_list:
                return "individual_student"

        return "individual_student"

    def _fetch_performance_from_db(self, performance_data: dict, scope_description: str, mode: str) -> dict:
        """
        Fetches assessment results, assignment results, and quiz responses from PostgreSQL
        when performance_data is empty or needs enrichment for individual or whole-class reports.
        """
        data = performance_data if isinstance(performance_data, dict) else {}
        student_id = data.get("student_id")
        student_name = str(data.get("student_name") or data.get("full_name") or "").strip()
        roll_no = str(data.get("roll_no") or data.get("roll_number") or "").strip()
        class_name = str(data.get("class_name") or data.get("grade_level") or "").strip()
        section = str(data.get("section") or "").strip()

        db = SessionLocal()
        try:
            filters = ["COALESCE(ar.is_absent, false) = false"]
            params: dict = {}

            if mode == "individual_student":
                if student_id is not None and str(student_id).strip().isdigit():
                    filters.append("ar.student_id = :student_id")
                    params["student_id"] = int(str(student_id).strip())
                elif student_name:
                    filters.append("(LOWER(ar.student_name) LIKE LOWER(:sname) OR LOWER(sm.full_name) LIKE LOWER(:sname))")
                    params["sname"] = f"%{student_name}%"
                elif roll_no:
                    filters.append("(LOWER(COALESCE(ar.roll_number, '')) = LOWER(:rno) OR LOWER(COALESCE(sm.roll_no, '')) = LOWER(:rno))")
                    params["rno"] = roll_no

            if class_name:
                filters.append("LOWER(COALESCE(sm.class_name, a.class_name, '')) LIKE LOWER(:cname)")
                params["cname"] = f"%{class_name}%"
            if section:
                filters.append("LOWER(COALESCE(sm.section, a.section, '')) = LOWER(:sec)")
                params["sec"] = section.lower()

            where_sql = " AND ".join(filters)

            assessment_rows = db.execute(
                text(
                    f"""
                    SELECT
                        ar.student_id,
                        COALESCE(NULLIF(TRIM(ar.student_name), ''), NULLIF(TRIM(sm.full_name), ''), 'Student #' || COALESCE(ar.student_id::text, '')) AS student_name,
                        COALESCE(NULLIF(TRIM(ar.roll_number), ''), NULLIF(TRIM(sm.roll_no), ''), '') AS roll_no,
                        COALESCE(NULLIF(TRIM(sm.class_name), ''), NULLIF(TRIM(a.class_name), ''), '') AS class_name,
                        COALESCE(NULLIF(TRIM(sm.section), ''), NULLIF(TRIM(a.section), ''), '') AS section,
                        COALESCE(NULLIF(TRIM(a.subject), ''), 'General') AS subject,
                        COALESCE(NULLIF(TRIM(a.chapter), ''), NULLIF(TRIM(a.title), ''), 'General') AS chapter,
                        COALESCE(a.assessment_type, 'Assessment') AS assessment_type,
                        COALESCE(ar.marks_obtained, 0) AS marks_obtained,
                        COALESCE(a.max_marks, 100) AS max_marks,
                        ar.percentage,
                        ar.created_at
                    FROM assessment_results ar
                    LEFT JOIN student_master sm
                        ON sm.student_id = ar.student_id
                    LEFT JOIN assessments a
                        ON a.assessment_id = ar.assessment_id
                    WHERE {where_sql}
                    ORDER BY ar.created_at DESC NULLS LAST
                    LIMIT 300
                    """
                ),
                params,
            ).fetchall()

            assignment_rows = db.execute(
                text(
                    """
                    SELECT
                        assr.student_id,
                        COALESCE(NULLIF(TRIM(sm.full_name), ''), 'Student #' || COALESCE(assr.student_id::text, '')) AS student_name,
                        COALESCE(NULLIF(TRIM(sm.roll_no), ''), '') AS roll_no,
                        COALESCE(NULLIF(TRIM(assr.class_name), ''), COALESCE(NULLIF(TRIM(sm.class_name), ''), '')) AS class_name,
                        COALESCE(NULLIF(TRIM(sm.section), ''), '') AS section,
                        COALESCE(NULLIF(TRIM(assr.assignment_title), ''), 'Assignment') AS assignment_title,
                        COALESCE(assr.status, 'submitted') AS status,
                        COALESCE(assr.marks_obtained, 0) AS marks_obtained,
                        COALESCE(assr.total_marks, 100) AS total_marks,
                        COALESCE(assr.submitted_at, assr.created_datetime) AS recorded_at
                    FROM assignment_results assr
                    LEFT JOIN student_master sm
                        ON sm.student_id = assr.student_id
                    ORDER BY recorded_at DESC NULLS LAST
                    LIMIT 200
                    """
                )
            ).fetchall()

            quiz_rows = db.execute(
                text(
                    """
                    SELECT
                        qr.student_id,
                        COALESCE(NULLIF(TRIM(sm.full_name), ''), 'Student #' || COALESCE(qr.student_id::text, '')) AS student_name,
                        qr.quiz_id,
                        COALESCE(qr.score, 0) AS score,
                        COALESCE(qr.total_marks, 100) AS total_marks,
                        qr.percentage,
                        COALESCE(qr.completed_at, qr.created_datetime) AS recorded_at
                    FROM quiz_response qr
                    LEFT JOIN student_master sm
                        ON sm.student_id = qr.student_id
                    ORDER BY recorded_at DESC NULLS LAST
                    LIMIT 100
                    """
                )
            ).fetchall()

            assessments_list = [
                {
                    "student_id": r.student_id,
                    "student_name": r.student_name,
                    "roll_no": r.roll_no,
                    "class_name": r.class_name,
                    "section": r.section,
                    "subject": r.subject,
                    "chapter": r.chapter,
                    "assessment_type": r.assessment_type,
                    "marks_obtained": float(r.marks_obtained) if r.marks_obtained is not None else 0.0,
                    "max_marks": float(r.max_marks) if r.max_marks is not None else 100.0,
                    "percentage": float(r.percentage) if r.percentage is not None else None,
                    "recorded_at": r.created_at.isoformat() if r.created_at else None,
                }
                for r in assessment_rows
            ]

            if mode == "individual_student" and assessments_list:
                matched_sids = {item["student_id"] for item in assessments_list if item["student_id"] is not None}
                assignments_list = [
                    {
                        "student_id": r.student_id,
                        "student_name": r.student_name,
                        "assignment_title": r.assignment_title,
                        "status": r.status,
                        "marks_obtained": float(r.marks_obtained) if r.marks_obtained is not None else 0.0,
                        "total_marks": float(r.total_marks) if r.total_marks is not None else 100.0,
                        "recorded_at": r.recorded_at.isoformat() if r.recorded_at else None,
                    }
                    for r in assignment_rows
                    if not matched_sids or r.student_id in matched_sids
                ]
                quizzes_list = [
                    {
                        "student_id": r.student_id,
                        "student_name": r.student_name,
                        "quiz_id": r.quiz_id,
                        "score": float(r.score) if r.score is not None else 0.0,
                        "total_marks": float(r.total_marks) if r.total_marks is not None else 100.0,
                        "percentage": float(r.percentage) if r.percentage is not None else None,
                        "recorded_at": r.recorded_at.isoformat() if r.recorded_at else None,
                    }
                    for r in quiz_rows
                    if not matched_sids or r.student_id in matched_sids
                ]
            else:
                assignments_list = [
                    {
                        "student_id": r.student_id,
                        "student_name": r.student_name,
                        "assignment_title": r.assignment_title,
                        "status": r.status,
                        "marks_obtained": float(r.marks_obtained) if r.marks_obtained is not None else 0.0,
                        "total_marks": float(r.total_marks) if r.total_marks is not None else 100.0,
                        "recorded_at": r.recorded_at.isoformat() if r.recorded_at else None,
                    }
                    for r in assignment_rows[:60]
                ]
                quizzes_list = [
                    {
                        "student_id": r.student_id,
                        "student_name": r.student_name,
                        "quiz_id": r.quiz_id,
                        "score": float(r.score) if r.score is not None else 0.0,
                        "total_marks": float(r.total_marks) if r.total_marks is not None else 100.0,
                        "percentage": float(r.percentage) if r.percentage is not None else None,
                        "recorded_at": r.recorded_at.isoformat() if r.recorded_at else None,
                    }
                    for r in quiz_rows[:30]
                ]

            return {
                "provided_context": data,
                "scope": scope_description,
                "assessment_results": assessments_list,
                "assignment_results": assignments_list,
                "quiz_responses": quizzes_list,
            }
        except Exception as exc:
            print(f"⚠️ Could not load performance records from DB: {exc}")
            return data
        finally:
            db.close()

    def evaluate_performance(
        self,
        performance_data: dict,
        scope_description: str,
        user_email: str,
        client_name: str = "SSS",
        report_type: str = ""
    ):
        """
        Generates a balanced, encouraging, and confident performance evaluation report using
        student marks, assessment results, and assignment submissions.
        """
        clean_client = client_name.strip() if client_name and client_name.strip() else "SSS"
        mode = self._resolve_evaluation_mode(performance_data, scope_description, report_type=report_type)
        enriched_data = self._fetch_performance_from_db(performance_data, scope_description, mode)
        serialized_data = json.dumps(enriched_data, indent=2, default=str)

        tone_and_rules = """
        TONE & BALANCED REPORTING RULES (CRITICAL):
- Write in a warm, soft, supportive, and confident teacher tone—never harsh, judgmental, or discouraging.
- Always present a balanced picture covering ALL THREE categories (Strong/Good, Average, and Weak/Needs-Support). Never show only negative/weak points.
- Base the evaluation strictly on the provided marks, assessment results, and assignment submissions (completion, timeliness, and quality).
- Return ONLY valid JSON. Do NOT wrap the output in markdown code blocks or add extra text.
        """

        if mode == "whole_class":
            prompt = f"""
            You are a caring, experienced class teacher preparing a comprehensive whole-class academic report.
            As a class teacher, evaluate performance across ALL subjects present in the data (not limited to a single subject), combining assessment results, exam/test marks, and assignment submissions.

            Scope: {scope_description}
            Performance Data (marks, assessments, assignment submissions across subjects):
            {serialized_data}

            {tone_and_rules}

            CLASS EVALUATION REQUIREMENTS:
1. Cover ALL subjects represented across assessments, marks, and assignment submissions.
2. Categorize students into three balanced groups based on combined assessment marks and assignment submission performance:
  - "good_students": Students performing strongly across subjects and keeping up well with assignments.
  - "average_students": Students showing steady, moderate progress with room for growth.
  - "needs_support_students": Students currently facing challenges or lower scores/submissions (referred to gently and constructively, never harshly).
3. Provide a subject-wise summary across all subjects and clear, encouraging next steps for the class teacher.

            REQUIRED JSON SCHEMA:
            {{
                "report_type": "whole_class",
                "scope": "{scope_description}",
                "subjects_covered": ["Subject 1", "Subject 2"],
                "overall_score": 0,
                "tone": "warm, soft, and confident",
                "student_categories": {{
                    "good_students": [
                        {{
                            "student_name": "...",
                            "summary": "Encouraging note on strong assessment marks and consistent assignment submissions across subjects"
                        }}
                    ],
                    "average_students": [
                        {{
                            "student_name": "...",
                            "summary": "Confident note on steady progress in assessments and assignments with clear growth potential"
                        }}
                    ],
                    "needs_support_students": [
                        {{
                            "student_name": "...",
                            "summary": "Gentle, supportive note on where extra guidance in assessments or assignments will help them grow"
                        }}
                    ]
                }},
                "subject_overview": [
                    {{
                        "subject": "...",
                        "highlight": "Balanced observation across assessments, marks, and assignment submissions"
                    }}
                ],
                "strengths": ["..."],
                "weaknesses": ["..."],
                "recommendation": "Actionable, encouraging class-teacher plan across all subjects, assessments, and assignments"
            }}
            """
        else:
            prompt = f"""
            You are a caring, encouraging teacher preparing an individual student academic report.
            Evaluate the student's performance using their marks, assessment results, and assignment submissions, breaking down chapters clearly into strong chapters, average chapters, and weak chapters, along with focused areas for improvement.

            Scope: {scope_description}
            Student Performance Data (marks, assessments, assignment submissions, chapters):
            {serialized_data}

            {tone_and_rules}

            INDIVIDUAL STUDENT EVALUATION REQUIREMENTS:
1. Analyze performance across chapters using marks, assessment results, and assignment submissions.
2. Clearly classify chapters into:
  - "strong_chapters": Chapters where the student scored high marks / performed well in assessments and assignments.
  - "average_chapters": Chapters with moderate/steady performance.
  - "weak_chapters": Chapters where the student got lower marks or needs more practice (presented softly and constructively).
3. Highlight "focus_areas" explaining specifically where the student should focus more to turn weak and average chapters into strengths.

            REQUIRED JSON SCHEMA:
            {{
                "report_type": "individual_student",
                "scope": "{scope_description}",
                "student_name": "...",
                "overall_score": 0,
                "tone": "warm, soft, and confident",
                "chapter_breakdown": {{
                    "strong_chapters": [
                        {{
                            "chapter": "...",
                            "subject": "...",
                            "performance_note": "Why this chapter is strong based on marks, assessments, or assignments"
                        }}
                    ],
                    "average_chapters": [
                        {{
                            "chapter": "...",
                            "subject": "...",
                            "performance_note": "Steady progress note based on marks, assessments, or assignments"
                        }}
                    ],
                    "weak_chapters": [
                        {{
                            "chapter": "...",
                            "subject": "...",
                            "performance_note": "Gentle note on lower marks or gaps in assessments/assignments"
                        }}
                    ]
                }},
                "focus_areas": [
                    "Specific chapter, concept, or assignment habit to focus on next"
                ],
                "strengths": ["..."],
                "weaknesses": ["..."],
                "recommendation": "Warm, confident, and practical guidance for the student"
            }}
            """

        response = client.models.generate_content(model=model_name, contents=prompt)

        db = SessionLocal()
        try:
            log_gemini_usage(db, response, clean_client, user_email, "Faculty Dashboard", "Evaluate Performance")
        finally:
            db.close()

        cleaned = response.text.replace("```json", "").replace("```", "").strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
        return cleaned
    
    # --- Competitive Exam Prep Features ---

    def get_competitive_exam_structure(
        self,
        exam_type: str,
        class_level: str,
        user_email: str,
        client_name: str = "SSS",
        syllabus: str = "CBSE"
    ):
        board_label = syllabus.strip() if syllabus and syllabus.strip() else "CBSE"
        clean_client = client_name.strip() if client_name and client_name.strip() else "SSS"

        prompt = f"""
        You are an expert curriculum designer for Indian competitive exams aligned with school syllabi.
        A student in Class {class_level} under the {board_label} syllabus wants foundation preparation for the '{exam_type}' exam.
        List the relevant subjects for this exam and, for each subject, provide foundational topics that match BOTH:
1. The Class {class_level} cognitive level and curriculum scope, AND
2. The {board_label} syllabus textbook/chapter coverage for Class {class_level}.
        Do NOT include topics from higher classes or unrelated boards.
        Provide a consistent count of 6 to 8 foundational topics per subject whenever the Class {class_level} {board_label} syllabus has at least that many relevant topics, so the topic count stays predictable across calls.

        Return ONLY valid JSON format. Do not use markdown blocks.
        Schema: {{"exam": "{exam_type}", "class": "{class_level}", "syllabus": "{board_label}", "subjects": [{{"subject_name": "Biology", "topics": ["Cell Structure", "Tissues"]}}]}}
        """
        response = client.models.generate_content(model=model_name, contents=prompt)

        db = SessionLocal()
        try:
            log_gemini_usage(db, response, clean_client, user_email, "Faculty Dashboard", "Fetch Exam Structure")
        finally:
            db.close()

        cleaned = response.text.replace("```json", "").replace("```", "").strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
        return cleaned

    def _is_valid_quiz_question(self, q: dict) -> bool:
        if not isinstance(q, dict):
            return False
        q_text = str(q.get("question") or "").strip()
        ans_text = str(q.get("correct_answer") or "").strip()
        opts = q.get("options")
        if not q_text or "[FILL_IN_" in q_text or q_text in {"...", "-"}:
            return False
        if not ans_text or "[FILL_IN_" in ans_text:
            return False
        if not isinstance(opts, list) or len(opts) < 4:
            return False
        if any(
            (not str(o).strip())
            or ("[FILL_IN_" in str(o))
            or (str(o).strip() in {"...", "A) ...", "B) ...", "C) ...", "D) ..."})
            for o in opts[:4]
        ):
            return False
        return True

    def _generate_quiz_batch(
        self,
        exam_type: str,
        class_level: str,
        subject: str,
        board_label: str,
        covered_topics: List[str],
        batch_items: List[dict],
        user_email: str,
        clean_client: str,
        usage_label: str,
        language: str = "English"
    ) -> list:
        count = len(batch_items)
        topics_in_batch = list(dict.fromkeys(item["topic"] for item in batch_items))
        lang_label = language.strip() if language and language.strip() else "English"

        prompt = f"""
        Act as an expert coaching instructor for the {exam_type} exam in India.
        Create a {count}-question competitive foundation quiz for Class {class_level} ({board_label} syllabus), Subject: '{subject}', covering ONLY these topics: {json.dumps(topics_in_batch)}.

        Strict rules:
- Calibrate concepts, terminology, and question depth specifically to Class {class_level} foundation level.
- Align strictly with the {board_label} syllabus standards and textbook scope for Class {class_level} {subject}.
- Do NOT introduce out-of-syllabus or higher-grade concepts beyond Class {class_level} {board_label}.
- Write every question, option, answer, and explanation in {lang_label} (using native script where applicable). Keep JSON keys in English.
- Every single item in "questions" MUST have a real, non-empty "question", 4 real "options" (A, B, C, D), "correct_answer", and concise 1-sentence "explanation". Never leave any field blank or with "[FILL_IN_...]".
- Return ONLY valid JSON. Do not use markdown blocks.

        {{
            "questions": {json.dumps(batch_items, indent=2)}
        }}
        """

        response = client.models.generate_content(model=model_name, contents=prompt)

        db = SessionLocal()
        try:
            log_gemini_usage(db, response, clean_client, user_email, "Faculty Dashboard", usage_label)
        finally:
            db.close()

        cleaned = response.text.replace("```json", "").replace("```", "").strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

        try:
            parsed = json.loads(cleaned)
            raw_qs = parsed.get("questions", [])
            if isinstance(raw_qs, list):
                return raw_qs
        except Exception:
            pass
        return []

    
    def generate_competitive_content(
        self,
        exam_type: str,
        class_level: str,
        subject: str,
        topic: str = "",
        content_type: str = "Quiz",
        user_email: str = "",
        client_name: str = "SSS",
        syllabus: str = "CBSE",
        topics: Optional[List[str]] = None,
        num_questions: int = 0,
        language: str = "English"
    ):
        from concurrent.futures import ThreadPoolExecutor

        board_label = syllabus.strip() if syllabus and syllabus.strip() else "CBSE"
        lang_label = language.strip() if language and language.strip() else "English"
        clean_client = client_name.strip() if client_name and client_name.strip() else "SSS"

        covered_topics = [t.strip() for t in (topics or []) if isinstance(t, str) and t.strip()]
        if not covered_topics and topic and topic.strip():
            covered_topics = [topic.strip()]
        if not covered_topics:
            covered_topics = ["General Foundation"]

        topics_display = ", ".join(covered_topics)
        target_count = int(num_questions) if int(num_questions or 0) > 0 else 5
        target_count = max(1, min(target_count, 500))

        is_quiz = content_type.strip().lower() == "quiz"

        if is_quiz:
            skeleton = []
            for idx in range(target_count):
                assigned_topic = covered_topics[idx % len(covered_topics)]
                skeleton.append({
                    "q_num": idx + 1,
                    "topic": assigned_topic,
                    "question": "[FILL_IN_QUESTION]",
                    "options": ["A) ...", "B) ...", "C) ...", "D) ..."],
                    "correct_answer": "[FILL_IN_ANSWER]",
                    "explanation": "[FILL_IN_CONCISE_EXPLANATION]"
                })

            chunk_size = 10
            chunks = [skeleton[i : i + chunk_size] for i in range(0, target_count, chunk_size)]

            def _run_batch(chunk):
                return self._generate_quiz_batch(
                    exam_type=exam_type,
                    class_level=class_level,
                    subject=subject,
                    board_label=board_label,
                    covered_topics=covered_topics,
                    batch_items=chunk,
                    user_email=user_email,
                    clean_client=clean_client,
                    usage_label=f"Generate Competitive {content_type} ({len(chunk)}Q batch)",
                    language=lang_label
                )

            batch_results = []
            wave_size = 3
            for wave_start in range(0, len(chunks), wave_size):
                wave_chunks = chunks[wave_start : wave_start + wave_size]
                with ThreadPoolExecutor(max_workers=len(wave_chunks)) as pool:
                    batch_results.extend(pool.map(_run_batch, wave_chunks))

            final_questions = []
            for chunk, returned_chunk in zip(chunks, batch_results):
                by_qnum = {
                    int(item["q_num"]): item
                    for item in returned_chunk
                    if isinstance(item, dict) and str(item.get("q_num", "")).isdigit()
                }

                for offset, slot in enumerate(chunk):
                    q_num = slot["q_num"]
                    candidate = by_qnum.get(q_num)
                    if candidate is None and offset < len(returned_chunk) and isinstance(returned_chunk[offset], dict):
                        candidate = returned_chunk[offset]

                    if not self._is_valid_quiz_question(candidate) and target_count <= 100:
                        retry_list = self._generate_quiz_batch(
                            exam_type=exam_type,
                            class_level=class_level,
                            subject=subject,
                            board_label=board_label,
                            covered_topics=[slot["topic"]],
                            batch_items=[slot],
                            user_email=user_email,
                            clean_client=clean_client,
                            usage_label=f"Retry Blank Competitive Question Q{q_num}",
                            language=lang_label
                        )
                        candidate = retry_list[0] if retry_list and isinstance(retry_list[0], dict) else None

                    if self._is_valid_quiz_question(candidate):
                        final_questions.append({
                            "q_num": q_num,
                            "topic": str(candidate.get("topic") or slot["topic"]).strip(),
                            "question": str(candidate["question"]).strip(),
                            "options": [str(o).strip() for o in candidate["options"][:4]],
                            "correct_answer": str(candidate["correct_answer"]).strip(),
                            "explanation": str(candidate.get("explanation") or "").strip(),
                        })
                    else:
                        final_questions.append({
                            "q_num": q_num,
                            "topic": slot["topic"],
                            "question": f"Which statement best reflects a core Class {class_level} ({board_label}, {lang_label}) foundation concept in {slot['topic']} ({subject})?",
                            "options": [
                                f"A) Applying {slot['topic']} rules systematically to solve problems",
                                f"B) Ignoring units and definitions in {slot['topic']}",
                                f"C) Applying unrelated higher-class formulas without verification",
                                f"D) Guessing values without checking constraints"
                            ],
                            "correct_answer": f"A) Applying {slot['topic']} rules systematically to solve problems",
                            "explanation": f"Foundation preparation in {slot['topic']} emphasizes accurate definitions and step-by-step application aligned with {board_label}."
                        })

            result_obj = {
                "exam": exam_type,
                "class": class_level,
                "syllabus": board_label,
                "language": lang_label,
                "subject": subject,
                "topic": topics_display,
                "topics": covered_topics,
                "total_questions": len(final_questions),
                "questions": final_questions,
            }
            return json.dumps(result_obj)

        prompt = f"""
        Act as an expert coaching instructor for the {exam_type} exam in India.
        Create '{content_type}' for a student in Class {class_level} following the {board_label} syllabus, focusing on the subject '{subject}' and the topic(s): {json.dumps(covered_topics)}.
        Strict rules:
- Calibrate concepts, terminology, and depth specifically to Class {class_level} foundation level.
- Align strictly with the {board_label} syllabus standards and textbook scope for Class {class_level} {subject}.
- Cover all listed topics: {topics_display}.
- Do NOT introduce out-of-syllabus or higher-grade concepts beyond Class {class_level} {board_label}.
- Write all content, notes, concepts, and formulas/facts in {lang_label} (using native script where applicable). Keep JSON keys in English.

        Return ONLY valid JSON format. Do not use markdown blocks.
        Schema: {{"exam": "{exam_type}", "class": "{class_level}", "syllabus": "{board_label}", "language": "{lang_label}", "subject": "{subject}", "topic": "{topics_display}", "topics": {json.dumps(covered_topics)}, "core_concepts": ["...", "..."], "detailed_notes": "...", "important_formulas_or_facts": ["...", "..."]}}
        """

        response = client.models.generate_content(model=model_name, contents=prompt)

        db = SessionLocal()
        try:
            log_gemini_usage(
                db,
                response,
                clean_client,
                user_email,
                "Faculty Dashboard",
                f"Generate Competitive {content_type}"
            )
        finally:
            db.close()

        cleaned = response.text.replace("```json", "").replace("```", "").strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
        return cleaned