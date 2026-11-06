"""Reproducible loading, auditing, and splitting of UCI dataset 697."""

from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "raw" / "data.csv"
EXPECTED_SHA256 = "3ef126de5cefff26eb11fbb4237f1a1401cb64b488e2f1d598c23cedeb4c45ae"
RANDOM_STATE = 2026
TARGET_ORDER = ["Dropout", "Enrolled", "Graduate"]

ENROLLMENT_CATEGORICAL = [
    "application_mode", "course", "daytime_evening_attendance", "previous_qualification"
]
ENROLLMENT_NUMERIC = [
    "application_order", "previous_qualification_grade", "admission_grade", "age_at_enrollment"
]
ENROLLMENT_FEATURES = ENROLLMENT_CATEGORICAL + ENROLLMENT_NUMERIC
FIRST_SEMESTER_FEATURES = [
    "curricular_units_1st_sem_credited", "curricular_units_1st_sem_enrolled",
    "curricular_units_1st_sem_evaluations", "curricular_units_1st_sem_approved",
    "curricular_units_1st_sem_grade", "curricular_units_1st_sem_without_evaluations"
]
TIMING_UNCONFIRMED = [
    "debtor", "tuition_fees_up_to_date", "scholarship_holder",
    "unemployment_rate", "inflation_rate", "gdp"
]
UNKNOWN_CODES = {
    "mother_s_qualification": 34, "father_s_qualification": 34,
    "mother_s_occupation": 99, "father_s_occupation": 99,
}


# Field definitions and historical code labels from UCI dataset 697.
# Source interpretation and metadata qualifications: docs/source_codebook.md.
FIELD_DESCRIPTIONS = {
    "marital_status": "Recorded marital-status category.",
    "application_mode": (
        "Admission route used to enter the course, coded under the historical Portuguese "
        "entry categories."
    ),
    "application_order": (
        "Position of the course in the student application preferences; the source defines "
        "0 as first choice and 9 as last choice."
    ),
    "course": (
        "Undergraduate degree-program identifier at the source institution; the numbers are"
        " nominal labels."
    ),
    "daytime_evening_attendance": "Attendance schedule: daytime or evening.",
    "previous_qualification": (
        "Education or qualification category recorded before entry; historical categories "
        "remain distinct."
    ),
    "previous_qualification_grade": (
        "Grade of the previous qualification, recorded on a 0-200 scale."
    ),
    "nationality": (
        "Recorded nationality category; the source header is spelled Nacionality."
    ),
    "mother_s_qualification": (
        "Mother's recorded education or qualification category, including an explicit "
        "unknown response."
    ),
    "father_s_qualification": (
        "Father's recorded education or qualification category, including an explicit "
        "unknown response."
    ),
    "mother_s_occupation": (
        "Mother's recorded occupation category; broad occupational groups and detailed "
        "groups coexist in the source coding."
    ),
    "father_s_occupation": (
        "Father's recorded occupation category; broad occupational groups and detailed "
        "groups coexist in the source coding."
    ),
    "admission_grade": "Admission grade recorded on a 0-200 scale.",
    "displaced": (
        "Recorded displaced-student indicator. UCI provides yes/no codes but no operational"
        " definition of displacement."
    ),
    "educational_special_needs": "Recorded indicator of educational special needs.",
    "debtor": (
        "Recorded indicator that the student is a debtor; the source does not identify the "
        "observation date."
    ),
    "tuition_fees_up_to_date": (
        "Recorded indicator that tuition fees are up to date; the source does not identify "
        "the observation date."
    ),
    "gender": "Gender category as encoded in the released administrative data.",
    "scholarship_holder": (
        "Recorded indicator that the student holds a scholarship; award type and "
        "observation date are not specified."
    ),
    "age_at_enrollment": "Student age at enrollment, in years.",
    "international": (
        "Recorded international-student indicator, separate from the nationality field."
    ),
    "curricular_units_1st_sem_credited": (
        "Number of curricular units recorded as credited in semester one."
    ),
    "curricular_units_1st_sem_enrolled": (
        "Number of curricular units in which the student is enrolled in semester one."
    ),
    "curricular_units_1st_sem_evaluations": (
        "Number of evaluations of curricular units in semester one; this is not the number "
        "of distinct evaluated units."
    ),
    "curricular_units_1st_sem_approved": (
        "Number of curricular units approved (passed) in semester one."
    ),
    "curricular_units_1st_sem_grade": (
        "Recorded average grade in semester one, on a 0-20 scale."
    ),
    "curricular_units_1st_sem_without_evaluations": (
        "Number of semester-one curricular units with no evaluations."
    ),
    "curricular_units_2nd_sem_credited": (
        "Number of curricular units recorded as credited in semester two."
    ),
    "curricular_units_2nd_sem_enrolled": (
        "Number of curricular units in which the student is enrolled in semester two."
    ),
    "curricular_units_2nd_sem_evaluations": (
        "Number of evaluations of curricular units in semester two; this is not the number "
        "of distinct evaluated units."
    ),
    "curricular_units_2nd_sem_approved": (
        "Number of curricular units approved (passed) in semester two."
    ),
    "curricular_units_2nd_sem_grade": (
        "Recorded average grade in semester two, on a 0-20 scale."
    ),
    "curricular_units_2nd_sem_without_evaluations": (
        "Number of semester-two curricular units with no evaluations."
    ),
    "unemployment_rate": (
        "Macroeconomic unemployment rate attached to the student record, expressed as a "
        "percentage."
    ),
    "inflation_rate": (
        "Macroeconomic inflation rate attached to the student record, expressed as a "
        "percentage."
    ),
    "gdp": (
        "Macroeconomic GDP field attached to the student record; the UCI metadata does not "
        "specify its unit or exact measure."
    ),
    "target": (
        "Recorded status at the normal duration of the course: Dropout, Enrolled, or "
        "Graduate. This is the prediction target, never an input."
    ),
}

FIELD_UNITS = {
    "marital_status": "nominal category code",
    "application_mode": "nominal category code",
    "application_order": "preference position; documented range 0-9",
    "course": "nominal category code",
    "daytime_evening_attendance": "nominal category code",
    "previous_qualification": "nominal category code",
    "previous_qualification_grade": "grade points; documented scale 0-200",
    "nationality": "nominal category code",
    "mother_s_qualification": "nominal category code",
    "father_s_qualification": "nominal category code",
    "mother_s_occupation": "nominal category code",
    "father_s_occupation": "nominal category code",
    "admission_grade": "grade points; documented scale 0-200",
    "displaced": "nominal category code",
    "educational_special_needs": "nominal category code",
    "debtor": "nominal category code",
    "tuition_fees_up_to_date": "nominal category code",
    "gender": "nominal category code",
    "scholarship_holder": "nominal category code",
    "age_at_enrollment": "years",
    "international": "nominal category code",
    "curricular_units_1st_sem_credited": "curricular-unit count; not ECTS credits",
    "curricular_units_1st_sem_enrolled": "curricular-unit count; not ECTS credits",
    "curricular_units_1st_sem_evaluations": "evaluation count",
    "curricular_units_1st_sem_approved": "curricular-unit count; not ECTS credits",
    "curricular_units_1st_sem_grade": "average grade points; documented scale 0-20",
    "curricular_units_1st_sem_without_evaluations": (
        "curricular-unit count; not ECTS credits"
    ),
    "curricular_units_2nd_sem_credited": "curricular-unit count; not ECTS credits",
    "curricular_units_2nd_sem_enrolled": "curricular-unit count; not ECTS credits",
    "curricular_units_2nd_sem_evaluations": "evaluation count",
    "curricular_units_2nd_sem_approved": "curricular-unit count; not ECTS credits",
    "curricular_units_2nd_sem_grade": "average grade points; documented scale 0-20",
    "curricular_units_2nd_sem_without_evaluations": (
        "curricular-unit count; not ECTS credits"
    ),
    "unemployment_rate": "percent",
    "inflation_rate": "percent",
    "gdp": "not specified in UCI metadata",
    "target": "outcome label",
}

FIELD_CODES = {
    "marital_status": {
        1: "single",
        2: "married",
        3: "widower",
        4: "divorced",
        5: "facto union",
        6: "legally separated",
    },
    "application_mode": {
        1: "1st phase - general contingent",
        2: "Ordinance No. 612/93",
        5: "1st phase - special contingent (Azores Island)",
        7: "Holders of other higher courses",
        10: "Ordinance No. 854-B/99",
        15: "International student (bachelor)",
        16: "1st phase - special contingent (Madeira Island)",
        17: "2nd phase - general contingent",
        18: "3rd phase - general contingent",
        26: "Ordinance No. 533-A/99, item b2) (Different Plan)",
        27: "Ordinance No. 533-A/99, item b3 (Other Institution)",
        39: "Over 23 years old",
        42: "Transfer",
        43: "Change of course",
        44: "Technological specialization diploma holders",
        51: "Change of institution/course",
        53: "Short cycle diploma holders",
        57: "Change of institution/course (International)",
    },
    "course": {
        33: "Biofuel Production Technologies",
        171: "Animation and Multimedia Design",
        8014: "Social Service (evening attendance)",
        9003: "Agronomy",
        9070: "Communication Design",
        9085: "Veterinary Nursing",
        9119: "Informatics Engineering",
        9130: "Equinculture",
        9147: "Management",
        9238: "Social Service",
        9254: "Tourism",
        9500: "Nursing",
        9556: "Oral Hygiene",
        9670: "Advertising and Marketing Management",
        9773: "Journalism and Communication",
        9853: "Basic Education",
        9991: "Management (evening attendance)",
    },
    "daytime_evening_attendance": {
        1: "daytime",
        0: "evening",
    },
    "previous_qualification": {
        1: "Secondary education",
        2: "Higher education - bachelor's degree",
        3: "Higher education - degree",
        4: "Higher education - master's",
        5: "Higher education - doctorate",
        6: "Frequency of higher education",
        9: "12th year of schooling - not completed",
        10: "11th year of schooling - not completed",
        12: "Other - 11th year of schooling",
        14: "10th year of schooling",
        15: "10th year of schooling - not completed",
        19: "Basic education 3rd cycle (9th/10th/11th year) or equiv.",
        38: "Basic education 2nd cycle (6th/7th/8th year) or equiv.",
        39: "Technological specialization course",
        40: "Higher education - degree (1st cycle)",
        42: "Professional higher technical course",
        43: "Higher education - master (2nd cycle)",
    },
    "nationality": {
        1: "Portuguese",
        2: "German",
        6: "Spanish",
        11: "Italian",
        13: "Dutch",
        14: "English",
        17: "Lithuanian",
        21: "Angolan",
        22: "Cape Verdean",
        24: "Guinean",
        25: "Mozambican",
        26: "Santomean",
        32: "Turkish",
        41: "Brazilian",
        62: "Romanian",
        100: "Moldova (Republic of)",
        101: "Mexican",
        103: "Ukrainian",
        105: "Russian",
        108: "Cuban",
        109: "Colombian",
    },
    "mother_s_qualification": {
        1: "Secondary Education - 12th Year of Schooling or Eq.",
        2: "Higher Education - Bachelor's Degree",
        3: "Higher Education - Degree",
        4: "Higher Education - Master's",
        5: "Higher Education - Doctorate",
        6: "Frequency of Higher Education",
        9: "12th Year of Schooling - Not Completed",
        10: "11th Year of Schooling - Not Completed",
        11: "7th Year (Old)",
        12: "Other - 11th Year of Schooling",
        14: "10th Year of Schooling",
        18: "General commerce course",
        19: "Basic Education 3rd Cycle (9th/10th/11th Year) or Equiv.",
        22: "Technical-professional course",
        26: "7th year of schooling",
        27: "2nd cycle of the general high school course",
        29: "9th Year of Schooling - Not Completed",
        30: "8th year of schooling",
        34: "Unknown",
        35: "Can't read or write",
        36: "Can read without having a 4th year of schooling",
        37: "Basic education 1st cycle (4th/5th year) or equiv.",
        38: "Basic Education 2nd Cycle (6th/7th/8th Year) or Equiv.",
        39: "Technological specialization course",
        40: "Higher education - degree (1st cycle)",
        41: "Specialized higher studies course",
        42: "Professional higher technical course",
        43: "Higher Education - Master (2nd cycle)",
        44: "Higher Education - Doctorate (3rd cycle)",
    },
    "father_s_qualification": {
        1: "Secondary Education - 12th Year of Schooling or Eq.",
        2: "Higher Education - Bachelor's Degree",
        3: "Higher Education - Degree",
        4: "Higher Education - Master's",
        5: "Higher Education - Doctorate",
        6: "Frequency of Higher Education",
        9: "12th Year of Schooling - Not Completed",
        10: "11th Year of Schooling - Not Completed",
        11: "7th Year (Old)",
        12: "Other - 11th Year of Schooling",
        13: "2nd year complementary high school course",
        14: "10th Year of Schooling",
        18: "General commerce course",
        19: "Basic Education 3rd Cycle (9th/10th/11th Year) or Equiv.",
        20: "Complementary High School Course",
        22: "Technical-professional course",
        25: "Complementary High School Course - not concluded",
        26: "7th year of schooling",
        27: "2nd cycle of the general high school course",
        29: "9th Year of Schooling - Not Completed",
        30: "8th year of schooling",
        31: "General Course of Administration and Commerce",
        33: "Supplementary Accounting and Administration",
        34: "Unknown",
        35: "Can't read or write",
        36: "Can read without having a 4th year of schooling",
        37: "Basic education 1st cycle (4th/5th year) or equiv.",
        38: "Basic Education 2nd Cycle (6th/7th/8th Year) or Equiv.",
        39: "Technological specialization course",
        40: "Higher education - degree (1st cycle)",
        41: "Specialized higher studies course",
        42: "Professional higher technical course",
        43: "Higher Education - Master (2nd cycle)",
        44: "Higher Education - Doctorate (3rd cycle)",
    },
    "mother_s_occupation": {
        0: "Student",
        1: (
            "Representatives of the Legislative Power and Executive Bodies, Directors, "
            "Directors and Executive Managers"
        ),
        2: "Specialists in Intellectual and Scientific Activities",
        3: "Intermediate Level Technicians and Professions",
        4: "Administrative staff",
        5: "Personal Services, Security and Safety Workers and Sellers",
        6: "Farmers and Skilled Workers in Agriculture, Fisheries and Forestry",
        7: "Skilled Workers in Industry, Construction and Craftsmen",
        8: "Installation and Machine Operators and Assembly Workers",
        9: "Unskilled Workers",
        10: "Armed Forces Professions",
        90: "Other Situation",
        99: "(blank)",
        122: "Health professionals",
        123: "teachers",
        125: "Specialists in information and communication technologies (ICT)",
        131: "Intermediate level science and engineering technicians and professions",
        132: "Technicians and professionals, of intermediate level of health",
        134: (
            "Intermediate level technicians from legal, social, sports, cultural and "
            "similar services"
        ),
        141: "Office workers, secretaries in general and data processing operators",
        143: (
            "Data, accounting, statistical, financial services and registry-related "
            "operators"
        ),
        144: "Other administrative support staff",
        151: "personal service workers",
        152: "sellers",
        153: "Personal care workers and the like",
        171: "Skilled construction workers and the like, except electricians",
        173: (
            "Skilled workers in printing, precision instrument manufacturing, jewelers, "
            "artisans and the like"
        ),
        175: (
            "Workers in food processing, woodworking, clothing and other industries and "
            "crafts"
        ),
        191: "cleaning workers",
        192: "Unskilled workers in agriculture, animal production, fisheries and forestry",
        193: (
            "Unskilled workers in extractive industry, construction, manufacturing and "
            "transport"
        ),
        194: "Meal preparation assistants",
    },
    "father_s_occupation": {
        0: "Student",
        1: (
            "Representatives of the Legislative Power and Executive Bodies, Directors, "
            "Directors and Executive Managers"
        ),
        2: "Specialists in Intellectual and Scientific Activities",
        3: "Intermediate Level Technicians and Professions",
        4: "Administrative staff",
        5: "Personal Services, Security and Safety Workers and Sellers",
        6: "Farmers and Skilled Workers in Agriculture, Fisheries and Forestry",
        7: "Skilled Workers in Industry, Construction and Craftsmen",
        8: "Installation and Machine Operators and Assembly Workers",
        9: "Unskilled Workers",
        10: "Armed Forces Professions",
        90: "Other Situation",
        99: "(blank)",
        101: "Armed Forces Officers",
        102: "Armed Forces Sergeants",
        103: "Other Armed Forces personnel",
        112: "Directors of administrative and commercial services",
        114: "Hotel, catering, trade and other services directors",
        121: (
            "Specialists in the physical sciences, mathematics, engineering and related "
            "techniques"
        ),
        122: "Health professionals",
        123: "teachers",
        124: (
            "Specialists in finance, accounting, administrative organization, public and "
            "commercial relations"
        ),
        131: "Intermediate level science and engineering technicians and professions",
        132: "Technicians and professionals, of intermediate level of health",
        134: (
            "Intermediate level technicians from legal, social, sports, cultural and "
            "similar services"
        ),
        135: "Information and communication technology technicians",
        141: "Office workers, secretaries in general and data processing operators",
        143: (
            "Data, accounting, statistical, financial services and registry-related "
            "operators"
        ),
        144: "Other administrative support staff",
        151: "personal service workers",
        152: "sellers",
        153: "Personal care workers and the like",
        154: "Protection and security services personnel",
        161: (
            "Market-oriented farmers and skilled agricultural and animal production workers"
        ),
        163: "Farmers, livestock keepers, fishermen, hunters and gatherers, subsistence",
        171: "Skilled construction workers and the like, except electricians",
        172: "Skilled workers in metallurgy, metalworking and similar",
        174: "Skilled workers in electricity and electronics",
        175: (
            "Workers in food processing, woodworking, clothing and other industries and "
            "crafts"
        ),
        181: "Fixed plant and machine operators",
        182: "assembly workers",
        183: "Vehicle drivers and mobile equipment operators",
        192: "Unskilled workers in agriculture, animal production, fisheries and forestry",
        193: (
            "Unskilled workers in extractive industry, construction, manufacturing and "
            "transport"
        ),
        194: "Meal preparation assistants",
        195: "Street vendors (except food) and street service providers",
    },
    "displaced": {
        1: "yes",
        0: "no",
    },
    "educational_special_needs": {
        1: "yes",
        0: "no",
    },
    "debtor": {
        1: "yes",
        0: "no",
    },
    "tuition_fees_up_to_date": {
        1: "yes",
        0: "no",
    },
    "gender": {
        1: "male",
        0: "female",
    },
    "scholarship_holder": {
        1: "yes",
        0: "no",
    },
    "international": {
        1: "yes",
        0: "no",
    },
    "target": {
        "Dropout": (
            "Recorded dropout from the course/institution; the descriptor includes changes "
            "of field or institution."
        ),
        "Enrolled": (
            "Still enrolled at the normal course duration, without recorded graduation; "
            "eventual outcome is not observed in this file."
        ),
        "Graduate": "Recorded as graduated at the normal course duration.",
    },
}

FIELD_NOTES = {
    "application_mode": (
        "Historical ordinance identifiers and entry routes are preserved; category codes "
        "have no numerical ordering."
    ),
    "application_order": (
        "The file has eight observed positions within the documented 0-9 range; a lower "
        "recorded position indicates an earlier preference."
    ),
    "course": (
        "Labels refer to the source institution and historical course names; they are not "
        "KTU programs."
    ),
    "previous_qualification": (
        "Source distinctions such as bachelor's degree, degree, and degree (1st cycle) are "
        "retained instead of merged."
    ),
    "nationality": (
        "Country labels follow the released historical codebook; nationality is not used as"
        " a substitute for the International indicator."
    ),
    "mother_s_qualification": (
        "Code 34 means Unknown. It is an observed category, not an empty CSV cell."
    ),
    "father_s_qualification": (
        "Code 34 means Unknown. It is an observed category, not an empty CSV cell."
    ),
    "mother_s_occupation": (
        "Code 99 means (blank); code 90 means Other Situation and is not the same as a "
        "blank response."
    ),
    "father_s_occupation": (
        "Code 99 means (blank); code 90 means Other Situation and is not the same as a "
        "blank response."
    ),
    "displaced": (
        "The source does not establish a distance threshold, residence rule, or refugee "
        "status; those meanings are not inferred."
    ),
    "gender": (
        "The file exposes only the two historical source categories. No broader identity "
        "classification is inferred."
    ),
    "curricular_units_1st_sem_credited": (
        "A count of credited curricular units, not the sum of ECTS credits. The source does"
        " not detail the credit-recognition mechanism."
    ),
    "curricular_units_2nd_sem_credited": (
        "A count of credited curricular units, not the sum of ECTS credits. The source does"
        " not detail the credit-recognition mechanism."
    ),
    "curricular_units_1st_sem_evaluations": (
        "Multiple evaluations can occur for a curricular unit; the count may exceed the "
        "number of enrolled units."
    ),
    "curricular_units_2nd_sem_evaluations": (
        "Multiple evaluations can occur for a curricular unit; the count may exceed the "
        "number of enrolled units."
    ),
    "curricular_units_1st_sem_grade": (
        "Zero is retained as recorded. The metadata does not specify the precise averaging "
        "denominator or a separate missing-grade code."
    ),
    "curricular_units_2nd_sem_grade": (
        "Zero is retained as recorded. The metadata does not specify the precise averaging "
        "denominator or a separate missing-grade code."
    ),
    "curricular_units_2nd_sem_without_evaluations": (
        "The UCI description repeats 1st semester in this row. The column name and "
        "descriptor Table 7 identify semester two."
    ),
    "gdp": (
        "Do not interpret the values as a currency amount or assume a GDP-growth "
        "percentage: neither unit nor transformation is stated in UCI metadata."
    ),
    "target": (
        "Dropout does not necessarily mean permanent departure from higher education. "
        "Enrolled is an unresolved course-end status, not eventual dropout or eventual "
        "graduation."
    ),
}


def clean_column_name(name):
    clean = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return "nationality" if clean == "nacionality" else clean


def load_data():
    """Keep the raw file unchanged; normalize headers only."""
    checksum = hashlib.sha256(RAW_PATH.read_bytes()).hexdigest()
    if checksum != EXPECTED_SHA256:
        raise ValueError("The raw file has changed. Review its provenance before reusing this split.")
    frame = pd.read_csv(RAW_PATH, sep=";")
    frame.columns = [clean_column_name(name) for name in frame.columns]
    if frame.shape != (4424, 37):
        raise ValueError(f"Unexpected shape: {frame.shape}")
    if set(frame["target"]) != set(TARGET_ORDER):
        raise ValueError("Unexpected target labels.")
    return frame


def audit_data(frame):
    return {
        "rows": len(frame),
        "columns_including_target": len(frame.columns),
        "candidate_features": len(frame.columns) - 1,
        "empty_cells": int(frame.isna().sum().sum()),
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_feature_rows": int(frame.drop(columns="target").duplicated().sum()),
        "target_counts": {key: int(frame["target"].eq(key).sum()) for key in TARGET_ORDER},
        "coded_unknown_or_blank": {key: int(frame[key].eq(code).sum()) for key, code in UNKNOWN_CODES.items()},
        "first_semester_zero_enrolled": int(frame["curricular_units_1st_sem_enrolled"].eq(0).sum()),
        "first_semester_zero_grade": int(frame["curricular_units_1st_sem_grade"].eq(0).sum()),
        "first_semester_approved_above_enrolled": int((frame["curricular_units_1st_sem_approved"] > frame["curricular_units_1st_sem_enrolled"]).sum()),
        "raw_sha256": EXPECTED_SHA256,
    }


def split_data(frame):
    """Reserve a fixed holdout before outcome-based exploration."""
    split_path = PROJECT_ROOT / "data" / "splits" / "split_manifest.json"
    if split_path.exists():
        manifest = json.loads(split_path.read_text())
        if manifest["raw_sha256"] != EXPECTED_SHA256:
            raise ValueError("Split manifest does not match the raw dataset.")
        train_indices = manifest["development_row_indices"]
        test_indices = manifest["holdout_row_indices"]
    else:
        train_indices, test_indices = train_test_split(
            np.arange(len(frame)), test_size=0.20, stratify=frame["target"],
            random_state=RANDOM_STATE,
        )
        train_indices = sorted(int(value) for value in train_indices)
        test_indices = sorted(int(value) for value in test_indices)
        manifest = {
            "raw_sha256": EXPECTED_SHA256, "random_state": RANDOM_STATE,
            "method": "stratified random 80/20 split; no cohort or outcome dates available",
            "row_index_definition": "zero-based CSV data row, excluding header",
            "development_row_indices": train_indices, "holdout_row_indices": test_indices,
        }
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text(json.dumps(manifest, indent=2) + "\n")
    if len(train_indices) != len(set(train_indices)) or len(test_indices) != len(set(test_indices)):
        raise ValueError("Split contains repeated row indices.")
    if len(train_indices) != 3539 or len(test_indices) != 885:
        raise ValueError("Split sizes do not match the fixed 80/20 protocol.")
    if set(train_indices) & set(test_indices):
        raise ValueError("Development and holdout rows overlap.")
    if set(train_indices) | set(test_indices) != set(range(len(frame))):
        raise ValueError("Split does not cover the complete dataset.")
    return frame.iloc[train_indices].copy(), frame.iloc[test_indices].copy()


def feature_policy(name):
    if name == "target":
        return "outcome", "Outcome at the nominal end of the course; never an input."
    if name in ENROLLMENT_FEATURES:
        return "enrollment_core", "Included in the eight-field enrollment comparison."
    if name in FIRST_SEMESTER_FEATURES:
        return "first_semester_comparison", "Available after semester one; retrospective comparison only."
    if name.startswith("curricular_units_2nd_sem"):
        return "later_semester_excluded", "Outside the two selected information sets."
    if name in TIMING_UNCONFIRMED:
        return "timing_unconfirmed_excluded", "Exact recording date is not established; excluded from both models."
    return "outside_core_scope", "Retained for the audit; excluded from the compact core models."


def make_dictionary(frame):
    """Describe every released field and retain source category definitions."""
    source_columns = list(pd.read_csv(RAW_PATH, sep=";", nrows=0).columns)
    numeric = set(ENROLLMENT_NUMERIC + FIRST_SEMESTER_FEATURES)
    numeric |= {name for name in frame if name.startswith("curricular_units_2nd_sem")}
    numeric |= {"unemployment_rate", "inflation_rate", "gdp"}
    records = []
    for original, name in zip(source_columns, frame.columns):
        role, rationale = feature_policy(name)
        analysis_type = (
            "outcome" if name == "target"
            else "numeric" if name in numeric
            else "categorical_code"
        )
        mapping = FIELD_CODES.get(name, {})
        documented_values = "; ".join(
            f"{code} = {label}" for code, label in mapping.items()
        )
        records.append({
            "original_name": original,
            "clean_name": name,
            "analysis_type": analysis_type,
            "policy": role,
            "rationale": rationale,
            "description": FIELD_DESCRIPTIONS[name],
            "units_or_scale": FIELD_UNITS[name],
            "documented_values_or_codes": documented_values,
            "distinct_values": int(frame[name].nunique()),
            "observed_min": frame[name].min() if name in numeric else "",
            "observed_max": frame[name].max() if name in numeric else "",
            "unknown_or_blank_code": (
                str(UNKNOWN_CODES[name]) if name in UNKNOWN_CODES else ""
            ),
            "interpretation_notes": FIELD_NOTES.get(name, ""),
            "source": "UCI dataset 697 variable metadata; docs/source_codebook.md",
        })
    return pd.DataFrame(records)


def semester_pass_rate(frame):
    denominator = frame["curricular_units_1st_sem_enrolled"].replace(0, np.nan)
    return frame["curricular_units_1st_sem_approved"] / denominator


def validation_folds(development):
    """Store five stratified fold labels keyed to original source-row indices."""
    path = PROJECT_ROOT / "data" / "splits" / "development_cv_folds.csv"
    if path.exists():
        assignments = pd.read_csv(path)
        if assignments["source_row_index"].duplicated().any():
            raise ValueError("Validation folds contain repeated row indices.")
        if set(assignments["source_row_index"]) != set(development.index):
            raise ValueError("Validation fold rows differ from the development split.")
        if set(assignments["validation_fold"]) != set(range(1, 6)):
            raise ValueError("Validation folds must be numbered 1 to 5.")
        return assignments
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    assignments = pd.DataFrame({"source_row_index": development.index, "validation_fold": 0})
    for fold, (_, validation_positions) in enumerate(splitter.split(development, development["target"]), start=1):
        assignments.loc[validation_positions, "validation_fold"] = fold
    assignments.to_csv(path, index=False)
    return assignments
