# Dropout detection after the first semester

## Classification errors

[Changes by outcome](../outputs/dropout_analysis/changes.csv) compare the enrollment and semester predictions for each of the 885 test students. The random forest corrected 57 dropout classifications and lost 26 it had previously classified correctly. Logistic regression corrected 47 and lost 28.

The [shared error table](../outputs/dropout_analysis/shared_misses.csv) groups students by the fraction of enrolled units they passed. A pass rate of exactly 75% falls in the third band. Students with no enrolled units form a separate group.

Among students above 75%, 67 of 564 dropped out (11.9%). Of those 67, both models missed 58 (86.6%). The first percentage measures how common dropout was in the group. The second measures how often the two classifiers missed the same cases.

## Development sample

The remaining analyses use the development records. In [courses.csv](../outputs/dropout_analysis/courses.csv), sum counts dropouts, size counts students and mean gives the dropout proportion. All 12 courses with at least 20 students in each extreme band had higher dropout proportions in the lowest band.

The [student profiles](../outputs/dropout_analysis/profiles.csv) cover the 2,210 students above 75%. Of these, 260 dropped out, 338 remained enrolled and 1,612 graduated. Tuition, debt and scholarship records have uncertain dates, so they appear only in descriptive tables.

## Ranking students for review

Both lists require semester results to determine eligibility. Within this group, the entry model uses eight enrollment fields. The semester model adds six academic fields. Both use logistic regression with C = 0.1 and no class weights. The target is recorded dropout. Enrolled and Graduate count as the other outcome.

Each student receives a score from a model fitted on the other four folds. The pipeline learns category indicators and numerical scaling on those training rows. Each validation fold contributes the requested fraction of its records, rounded down. Equal model scores follow source row order. The random and lowest-pass-rate benchmarks average over ties at the cutoff.

| Review capacity | Places | Entry cases | Semester cases | Entry cases passing every unit | Semester cases passing every unit |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10% | 219 | 65 | 76 | 24 | 16 |
| 20% | 441 | 104 | 127 | 40 | 30 |
| 30% | 661 | 134 | 171 | 50 | 52 |
| 50% | 1,104 | 192 | 208 | 86 | 76 |

The 20% limit is illustrative. Random selection would find about 52 cases and starting with the lowest pass rates would find about 104. Adding semester records reduced the places allocated to students passing every unit from 243 to 121. Of 117 dropout cases in that subgroup, the count selected fell by ten. Among other eligible students it rose by 33.

## Sensitivity to fold assignment

In [review_lists.csv](../outputs/dropout_analysis/review_lists.csv), seed 2026 uses the original folds restricted to eligible students. Seeds 2027–2046 repartition those students into five folds stratified by recorded dropout. The columns found and perfect_found count selected dropout cases overall and among students passing all units. The corresponding list sizes are places and perfect_places.

At 20% capacity, the semester model found 11 to 30 additional cases overall and 4 to 12 fewer among students passing all units across the 20 alternative splits. At 30%, the original folds showed two more cases in that subgroup, while 17 alternative splits showed fewer.

These comparisons followed inspection of the original test errors. Reusing the same students measures sensitivity to the split. A later cohort with withdrawal dates would be needed to evaluate timely outreach.
