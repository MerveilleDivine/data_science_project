# Source field codebook

This codebook documents the released UCI 697 fields and their historical category labels. The companion `data_dictionary.csv` contains all 37 field definitions, units or scales, observed ranges, model-inclusion policies, and interpretation notes. Category codes are labels; numerical distances between them have no meaning.

Definitions and mappings were checked against the [UCI variable metadata](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) and its [metadata API](https://archive.ics.uci.edu/api/dataset?id=697) on 6 November 2026. The dataset is attributed to Realinho, Vieira Martins, Machado, and Baptista (2021), [DOI: 10.24432/C5MC89](https://doi.org/10.24432/C5MC89), licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Category names follow that release rather than a modern recoding.

The [dataset descriptor](https://doi.org/10.3390/data7110146), Realinho et al. (2022), supplies the outcome context and semester-two table used below. The downloaded CSV remains unchanged; this project standardizes headers and documents the values.

## Recorded outcomes

The target describes status at the normal duration of the course. These are administrative course-end labels, with no individual event dates in the released CSV.

| Label | Meaning |
| --- | --- |
| `Dropout` | Recorded dropout from the course/institution; the descriptor includes changes of field or institution. |
| `Enrolled` | Still enrolled at the normal course duration, without recorded graduation; eventual outcome is not observed in this file. |
| `Graduate` | Recorded as graduated at the normal course duration. |

The descriptor explicitly uses a course/institution perspective for dropout: a change of field or institution can be counted as dropout even when the student continues elsewhere. `Enrolled` means the student remains enrolled at the course-end observation; it does not identify the eventual outcome.

## Numerical fields and source qualifications

| Fields | Recorded quantity or scale |
| --- | --- |
| Application order | Preference position; UCI specifies 0 as first choice and 9 as last choice. The file contains eight positions within 0-9. |
| Previous qualification grade; admission grade | Grade points on the documented 0-200 scale. |
| Age at enrollment | Years at enrollment. |
| Semester-one and semester-two credited, enrolled, approved, and without-evaluations fields | Counts of curricular units. These are not ECTS credit totals. Approved means passed. |
| Semester-one and semester-two evaluations | Counts of evaluations, which may exceed distinct curricular-unit counts. |
| Semester-one and semester-two grade | Recorded average grade on the documented 0-20 scale. Zero is retained; the precise averaging denominator is unspecified. |
| Unemployment rate; inflation rate | Percent, as specified by UCI. |
| GDP | A macroeconomic GDP field. UCI gives no unit or precise measure; it is not relabeled as GDP growth or a currency amount. |

Parental qualification code `34` is **Unknown**. Parental occupation code `99` is **(blank)**. These are populated categorical values, so the absence of empty CSV cells does not establish complete information. Occupation code `90`, **Other Situation**, remains a separate response. All values are retained.

The UCI description for `Curricular units 2nd sem (without evaluations)` repeats “1st semester.” This codebook follows the column name and the descriptor's Table 7, which place it in semester two. UCI also lists semester-average grades as integer variables even though the released values contain fractions; this project treats them as numerical measurements.

The `Displaced` metadata specifies only yes/no coding. It supplies no operational residence criterion and does not establish refugee status. Precise snapshot dates for debt, tuition payment, scholarships, and macroeconomic fields are not available in this file; their exclusion policies remain in the data dictionary.

## Category mappings

The first four tables document all nominal inputs used in the models. The remaining mappings describe source fields retained for the audit. Historical labels such as the separate higher-education degree categories are preserved rather than merged.

### Application mode

Clean field name: `application_mode`.

| Code | Historical source label |
| --- | --- |
| 1 | 1st phase - general contingent |
| 2 | Ordinance No. 612/93 |
| 5 | 1st phase - special contingent (Azores Island) |
| 7 | Holders of other higher courses |
| 10 | Ordinance No. 854-B/99 |
| 15 | International student (bachelor) |
| 16 | 1st phase - special contingent (Madeira Island) |
| 17 | 2nd phase - general contingent |
| 18 | 3rd phase - general contingent |
| 26 | Ordinance No. 533-A/99, item b2) (Different Plan) |
| 27 | Ordinance No. 533-A/99, item b3 (Other Institution) |
| 39 | Over 23 years old |
| 42 | Transfer |
| 43 | Change of course |
| 44 | Technological specialization diploma holders |
| 51 | Change of institution/course |
| 53 | Short cycle diploma holders |
| 57 | Change of institution/course (International) |

### Course

Clean field name: `course`.

| Code | Historical source label |
| --- | --- |
| 33 | Biofuel Production Technologies |
| 171 | Animation and Multimedia Design |
| 8014 | Social Service (evening attendance) |
| 9003 | Agronomy |
| 9070 | Communication Design |
| 9085 | Veterinary Nursing |
| 9119 | Informatics Engineering |
| 9130 | Equinculture |
| 9147 | Management |
| 9238 | Social Service |
| 9254 | Tourism |
| 9500 | Nursing |
| 9556 | Oral Hygiene |
| 9670 | Advertising and Marketing Management |
| 9773 | Journalism and Communication |
| 9853 | Basic Education |
| 9991 | Management (evening attendance) |

### Daytime/evening attendance

Clean field name: `daytime_evening_attendance`.

| Code | Historical source label |
| --- | --- |
| 1 | daytime |
| 0 | evening |

### Previous qualification

Clean field name: `previous_qualification`.

| Code | Historical source label |
| --- | --- |
| 1 | Secondary education |
| 2 | Higher education - bachelor's degree |
| 3 | Higher education - degree |
| 4 | Higher education - master's |
| 5 | Higher education - doctorate |
| 6 | Frequency of higher education |
| 9 | 12th year of schooling - not completed |
| 10 | 11th year of schooling - not completed |
| 12 | Other - 11th year of schooling |
| 14 | 10th year of schooling |
| 15 | 10th year of schooling - not completed |
| 19 | Basic education 3rd cycle (9th/10th/11th year) or equiv. |
| 38 | Basic education 2nd cycle (6th/7th/8th year) or equiv. |
| 39 | Technological specialization course |
| 40 | Higher education - degree (1st cycle) |
| 42 | Professional higher technical course |
| 43 | Higher education - master (2nd cycle) |

### Marital Status

Clean field name: `marital_status`.

| Code | Historical source label |
| --- | --- |
| 1 | single |
| 2 | married |
| 3 | widower |
| 4 | divorced |
| 5 | facto union |
| 6 | legally separated |

### Nacionality

Clean field name: `nationality`.

| Code | Historical source label |
| --- | --- |
| 1 | Portuguese |
| 2 | German |
| 6 | Spanish |
| 11 | Italian |
| 13 | Dutch |
| 14 | English |
| 17 | Lithuanian |
| 21 | Angolan |
| 22 | Cape Verdean |
| 24 | Guinean |
| 25 | Mozambican |
| 26 | Santomean |
| 32 | Turkish |
| 41 | Brazilian |
| 62 | Romanian |
| 100 | Moldova (Republic of) |
| 101 | Mexican |
| 103 | Ukrainian |
| 105 | Russian |
| 108 | Cuban |
| 109 | Colombian |

### Mother's qualification

Clean field name: `mother_s_qualification`.

| Code | Historical source label |
| --- | --- |
| 1 | Secondary Education - 12th Year of Schooling or Eq. |
| 2 | Higher Education - Bachelor's Degree |
| 3 | Higher Education - Degree |
| 4 | Higher Education - Master's |
| 5 | Higher Education - Doctorate |
| 6 | Frequency of Higher Education |
| 9 | 12th Year of Schooling - Not Completed |
| 10 | 11th Year of Schooling - Not Completed |
| 11 | 7th Year (Old) |
| 12 | Other - 11th Year of Schooling |
| 14 | 10th Year of Schooling |
| 18 | General commerce course |
| 19 | Basic Education 3rd Cycle (9th/10th/11th Year) or Equiv. |
| 22 | Technical-professional course |
| 26 | 7th year of schooling |
| 27 | 2nd cycle of the general high school course |
| 29 | 9th Year of Schooling - Not Completed |
| 30 | 8th year of schooling |
| 34 | Unknown |
| 35 | Can't read or write |
| 36 | Can read without having a 4th year of schooling |
| 37 | Basic education 1st cycle (4th/5th year) or equiv. |
| 38 | Basic Education 2nd Cycle (6th/7th/8th Year) or Equiv. |
| 39 | Technological specialization course |
| 40 | Higher education - degree (1st cycle) |
| 41 | Specialized higher studies course |
| 42 | Professional higher technical course |
| 43 | Higher Education - Master (2nd cycle) |
| 44 | Higher Education - Doctorate (3rd cycle) |

### Father's qualification

Clean field name: `father_s_qualification`.

| Code | Historical source label |
| --- | --- |
| 1 | Secondary Education - 12th Year of Schooling or Eq. |
| 2 | Higher Education - Bachelor's Degree |
| 3 | Higher Education - Degree |
| 4 | Higher Education - Master's |
| 5 | Higher Education - Doctorate |
| 6 | Frequency of Higher Education |
| 9 | 12th Year of Schooling - Not Completed |
| 10 | 11th Year of Schooling - Not Completed |
| 11 | 7th Year (Old) |
| 12 | Other - 11th Year of Schooling |
| 13 | 2nd year complementary high school course |
| 14 | 10th Year of Schooling |
| 18 | General commerce course |
| 19 | Basic Education 3rd Cycle (9th/10th/11th Year) or Equiv. |
| 20 | Complementary High School Course |
| 22 | Technical-professional course |
| 25 | Complementary High School Course - not concluded |
| 26 | 7th year of schooling |
| 27 | 2nd cycle of the general high school course |
| 29 | 9th Year of Schooling - Not Completed |
| 30 | 8th year of schooling |
| 31 | General Course of Administration and Commerce |
| 33 | Supplementary Accounting and Administration |
| 34 | Unknown |
| 35 | Can't read or write |
| 36 | Can read without having a 4th year of schooling |
| 37 | Basic education 1st cycle (4th/5th year) or equiv. |
| 38 | Basic Education 2nd Cycle (6th/7th/8th Year) or Equiv. |
| 39 | Technological specialization course |
| 40 | Higher education - degree (1st cycle) |
| 41 | Specialized higher studies course |
| 42 | Professional higher technical course |
| 43 | Higher Education - Master (2nd cycle) |
| 44 | Higher Education - Doctorate (3rd cycle) |

### Mother's occupation

Clean field name: `mother_s_occupation`.

| Code | Historical source label |
| --- | --- |
| 0 | Student |
| 1 | Representatives of the Legislative Power and Executive Bodies, Directors, Directors and Executive Managers |
| 2 | Specialists in Intellectual and Scientific Activities |
| 3 | Intermediate Level Technicians and Professions |
| 4 | Administrative staff |
| 5 | Personal Services, Security and Safety Workers and Sellers |
| 6 | Farmers and Skilled Workers in Agriculture, Fisheries and Forestry |
| 7 | Skilled Workers in Industry, Construction and Craftsmen |
| 8 | Installation and Machine Operators and Assembly Workers |
| 9 | Unskilled Workers |
| 10 | Armed Forces Professions |
| 90 | Other Situation |
| 99 | (blank) |
| 122 | Health professionals |
| 123 | teachers |
| 125 | Specialists in information and communication technologies (ICT) |
| 131 | Intermediate level science and engineering technicians and professions |
| 132 | Technicians and professionals, of intermediate level of health |
| 134 | Intermediate level technicians from legal, social, sports, cultural and similar services |
| 141 | Office workers, secretaries in general and data processing operators |
| 143 | Data, accounting, statistical, financial services and registry-related operators |
| 144 | Other administrative support staff |
| 151 | personal service workers |
| 152 | sellers |
| 153 | Personal care workers and the like |
| 171 | Skilled construction workers and the like, except electricians |
| 173 | Skilled workers in printing, precision instrument manufacturing, jewelers, artisans and the like |
| 175 | Workers in food processing, woodworking, clothing and other industries and crafts |
| 191 | cleaning workers |
| 192 | Unskilled workers in agriculture, animal production, fisheries and forestry |
| 193 | Unskilled workers in extractive industry, construction, manufacturing and transport |
| 194 | Meal preparation assistants |

### Father's occupation

Clean field name: `father_s_occupation`.

| Code | Historical source label |
| --- | --- |
| 0 | Student |
| 1 | Representatives of the Legislative Power and Executive Bodies, Directors, Directors and Executive Managers |
| 2 | Specialists in Intellectual and Scientific Activities |
| 3 | Intermediate Level Technicians and Professions |
| 4 | Administrative staff |
| 5 | Personal Services, Security and Safety Workers and Sellers |
| 6 | Farmers and Skilled Workers in Agriculture, Fisheries and Forestry |
| 7 | Skilled Workers in Industry, Construction and Craftsmen |
| 8 | Installation and Machine Operators and Assembly Workers |
| 9 | Unskilled Workers |
| 10 | Armed Forces Professions |
| 90 | Other Situation |
| 99 | (blank) |
| 101 | Armed Forces Officers |
| 102 | Armed Forces Sergeants |
| 103 | Other Armed Forces personnel |
| 112 | Directors of administrative and commercial services |
| 114 | Hotel, catering, trade and other services directors |
| 121 | Specialists in the physical sciences, mathematics, engineering and related techniques |
| 122 | Health professionals |
| 123 | teachers |
| 124 | Specialists in finance, accounting, administrative organization, public and commercial relations |
| 131 | Intermediate level science and engineering technicians and professions |
| 132 | Technicians and professionals, of intermediate level of health |
| 134 | Intermediate level technicians from legal, social, sports, cultural and similar services |
| 135 | Information and communication technology technicians |
| 141 | Office workers, secretaries in general and data processing operators |
| 143 | Data, accounting, statistical, financial services and registry-related operators |
| 144 | Other administrative support staff |
| 151 | personal service workers |
| 152 | sellers |
| 153 | Personal care workers and the like |
| 154 | Protection and security services personnel |
| 161 | Market-oriented farmers and skilled agricultural and animal production workers |
| 163 | Farmers, livestock keepers, fishermen, hunters and gatherers, subsistence |
| 171 | Skilled construction workers and the like, except electricians |
| 172 | Skilled workers in metallurgy, metalworking and similar |
| 174 | Skilled workers in electricity and electronics |
| 175 | Workers in food processing, woodworking, clothing and other industries and crafts |
| 181 | Fixed plant and machine operators |
| 182 | assembly workers |
| 183 | Vehicle drivers and mobile equipment operators |
| 192 | Unskilled workers in agriculture, animal production, fisheries and forestry |
| 193 | Unskilled workers in extractive industry, construction, manufacturing and transport |
| 194 | Meal preparation assistants |
| 195 | Street vendors (except food) and street service providers |

### Displaced

Clean field name: `displaced`.

| Code | Historical source label |
| --- | --- |
| 1 | yes |
| 0 | no |

### Educational special needs

Clean field name: `educational_special_needs`.

| Code | Historical source label |
| --- | --- |
| 1 | yes |
| 0 | no |

### Debtor

Clean field name: `debtor`.

| Code | Historical source label |
| --- | --- |
| 1 | yes |
| 0 | no |

### Tuition fees up to date

Clean field name: `tuition_fees_up_to_date`.

| Code | Historical source label |
| --- | --- |
| 1 | yes |
| 0 | no |

### Gender

Clean field name: `gender`.

| Code | Historical source label |
| --- | --- |
| 1 | male |
| 0 | female |

### Scholarship holder

Clean field name: `scholarship_holder`.

| Code | Historical source label |
| --- | --- |
| 1 | yes |
| 0 | no |

### International

Clean field name: `international`.

| Code | Historical source label |
| --- | --- |
| 1 | yes |
| 0 | no |
