pip install -r requirements.txt
python generate_data.py
python part_a_ingest.py
python part_a_clean.py
python build_db.py
python run_queries.py
python part_b_reconcile.py
python part_c_stats.py
pytest -q tests/test_charts.py > outputs/pytest_charts.txt
python part_d_model.py
python part_e_extract.py
python rag.py
python guards.py
pytest -q tests/test_app.py > outputs/pytest_app.txt
python part_e_queue.py
Part A: Ingest, validate and clean
What was built
File	Role
part_a_ingest.py	fetch_all(api, per_page=50, sleep=time.sleep): pagination, Retry-After, exponential backoff, 5-failure limit, de-duplication by ticket_id. Reads the token from CARE_API_TOKEN, default demo-key, and never prints it.
schema_check.py	SCHEMA and validate_record, with safe_int and safe_float. It normalises nothing.
part_a_clean.py	Audit, raw and clean validation, the ten cleaning steps, clean tickets and usage, the rejected-rows log, the double-run hash check, the imputation experiment.
Measured results
Output file	What it shows
outputs/ingest_report.json	3,594 rows fetched in 83 calls (72 pages with data), 12 repeated tickets removed, 3,582 unique. 9 rate-limit replies (429) and 1 timeout cost 19 simulated seconds. The missing-header call returned 401 and was not retried.
outputs/audit_report.csv	14 checks on the raw export (see A-1).
outputs/validation_report.csv	1,255 raw rows with at least one violation; 0 after cleaning.
outputs/clean_log.json	30 exact and 20 stale duplicates dropped, 12 subscribers rejected, 96 / 68 / 25 values imputed (tenure, charges, calls), 70 billing mismatches flagged, 18 unreadable dates flagged, 2,388 subscribers out. The two SHA-256 hashes of data/clean/subscribers.csv are equal.
outputs/rejected_rows.csv	98 rows: 12 subscribers (5 missing plan, 7 unknown plan), 14 tickets, 72 usage rows.
outputs/imputation_experiment.csv	Mean absolute error of three imputation strategies (see A-2).

Clean outputs: data/clean/subscribers.csv (2,388 rows, 19 columns), data/clean/tickets.csv (3,568 rows, 76 still open), data/clean/monthly_usage.csv (14,328 rows).

A-1. The three audit findings that would distort a churn model most

The first is duplicated subscribers: exact_duplicate_rows is 30 and key_duplicate_rows_after_exact is 20, so 50 of the 2,450 raw rows are repeats. Left alone, they put the same subscriber into both the training and the test split, which inflates every score, and the 20 stale copies also carry a different monthly charge, so the model would learn from a price the customer no longer pays. The second is the contract column: contract_distinct_raw is 13 for what is really three contract types, and validation_report.csv shows 1,136 rows breaking the allowed-values rule. One-hot encoding that column would split one signal into 13 thin categories, and contract is one of the strongest churn drivers. The third is the numeric gaps and impossible values: missing_tenure_months is 90, missing_monthly_charges_inr is 60 and monthly_charges_not_positive is 8, and tenure_out_of_range is 6 (values such as 999 and -4). Tenure and charges are among the strongest predictors, and a tenure of 999 would also stretch the scale of a standardised feature for every other row.

A-2. Trade-off: imputing monthly_charges_inr

I compared three strategies by hiding 200 known charges (random.Random(7)) and imputing them from the remaining rows (outputs/imputation_experiment.csv):

Strategy	MAE per subscriber (INR)
global_mean	194.38
global_median	187.15
plan_median	50.25

I used plan_median. A wrong choice would have cost about INR 137 to 144 more per subscriber (187.15 or 194.38 against 50.25), which is roughly the price gap between two neighbouring plans. Across the 68 imputed charges that is about INR 9,800 of wrong monthly billing information in the feature table if the global mean had been used. The error matters because charges are one of the stronger churn signals in Part D, so a global fill would have pushed cheap-plan subscribers towards the high-risk end.

The rejected global median would be better when plan_id cannot be trusted or is missing (5 such rows were rejected here for exactly that reason), or when a plan has so few remaining rows that its own median is noisy. The cost of my choice is that it depends on a correct plan_id and on every plan having enough observations.

Before you submit, replace the three MAE values above with the ones your own outputs/imputation_experiment.csv contains. The figures above are the reference values from the brief, and your run should land within the stated bands (plan_median at most 80, the other two at least 150).
B-1:
Engine choice. q07 and q08 timings come from about 2,400 or 14,000 rows, so say plainly that they don't extrapolate. The argument for 100 million rows should rest on architecture: single-threaded row-store SQLite against columnar, vectorised DuckDB against in-memory pandas needing all the data in RAM.
UNION versus UNION ALL. The 240-row gap is exactly the intersect, the subscribers who raised both ticket types. UNION ALL counts them twice, so it suits totals of events or rows. UNION de-duplicates, so it suits counting distinct people.
B-2: Write one line per failed insert, each covering the mistake it prevented and the downstream damage, for example:
P99 plan: a plan that doesn't exist makes plan joins silently drop the subscriber.
Duplicate S0001: revenue and churn get double-counted.
Duplicate phone: one customer ends up with two accounts, or you contact the wrong person.
NULL name: outreach lists have blanks.
Ticket for S9999: orphan tickets inflate ticket counts.

When the six reconciliation rows read true, send me anything that doesn't match and we'll debug it, or move on to Part C.

python part_c_stats.py
pytest -q tests/test_charts.py > outputs/pytest_charts.txt
C-1. Hypothesis tests (α = 0.05)

Test	H0 / H1	Why this test	Plain-English decision
T1	H0: mean resolution = 24 h. H1: mean ≠ 24 h.	One group against a fixed target, so a one-sample t.	Average resolution is about 26.1 hours, which is reliably above the 24-hour promise (t = 7.30).
T2	H0: weekday and weekend means are equal. H1: they differ.	Two independent groups of tickets, so a two-sample t.	We can't show weekend tickets are handled differently (t = −1.34, p about 0.18).
T3	H0: mean (before − after) = 0. H1: it is not 0.	The same 30 agents are measured twice, so the data is paired. An independent test would waste that pairing.	Resolution times dropped after the training (t = 4.82).
T4	H0: all four metro cities have equal mean time. H1: at least one differs.	More than two groups, so ANOVA. Several t-tests would inflate the false-alarm rate.	Cities are not equally fast (F = 12.38).
T5	H0: channel mix is independent of city. H1: it depends on city.	Both variables are categorical counts, so a chi-square test on the count table.	The app, call and store mix differs by city (χ² = 42.39, df 6).

Three of these p-values come from my own recomputation, not from hypothesis_tests.csv. Check them against your file. T1 and T3 should be below 1e-3, T2 should be between 0.10 and 0.30, T4 below 1e-6 and T5 below 1e-5.

C-2. Trade-off: sample size

At a true mean of 24, which is H0 being true, the Type I error rate is 0.0685 at 40 tickets and 0.0555 at 160. Both are close to the nominal 5%.
At a true mean of 28, power is 0.26 at 40 tickets and 0.8915 at 160. At 40 tickets, a real 4-hour delay is missed about 74% of the time.
Moving from 40 to 160 tickets per study means 120 more tickets to review per study, which is four times the review work. In return, power rises from 26% to 89%.

C-3. Charts

City bar. The audience is care operations managers. The message is that Hyderabad is slowest at about 30 hours against about 23.5 for Bengaluru. Bars suit a comparison of a few categories, and the y-axis starts at 0 so the heights are not exaggerated.
Histogram. The audience is the service-level owner. The message is that the median is 21.9 h but the mean is 26.1 h, because a long tail of slow tickets pulls the mean up. A histogram shows the shape of a distribution, which a single average hides.
Heatmap. The audience is the data science team. The message is the strongest correlation with churn and its r value. Copy both from the chart title, or print them in your code. A heatmap shows many pairs at once and helps spot redundant features and suspicious columns, such as the leak column retention_offer_declined.

C-4. Trade-off: outlier rule

The IQR is 32.9 − 14.9 = 18.0 h.
I would use IQR 1.5, which flags tickets above about 59.9 h. That sends 160 tickets, or 4.6% of 3,492, to manual review.
The stricter IQR 3.0 rule (fence about 86.9 h) sends only 34 tickets. It misses 126 tickets that are already more than twice the median.
The looser IQR 1.0 rule (fence about 50.9 h) sends 254 tickets, which is 94 more reviews than the 1.5 rule.
The z-score 3 rule sends 64 tickets. It uses the mean and standard deviation, which the long tail itself inflates, so it under-flags compared with the IQR rule.
D-1. Leaks. cancellation_reason (AUC 1.000) and retention_offer_declined (AUC 0.923) are recorded as part of the cancellation process. They exist only after the subscriber has already decided to leave, so they are not known at prediction time. Adding them lifts test AUC from 0.860 to 1.000. The largest coefficient becomes 3.64 against a median of 0.17 for the others. A production check would be to reject any feature whose single-feature AUC is 0.90 or higher, or whose timestamp falls after the prediction moment.

D-2. Model choice. I would ship logistic regression. It has the best CV AUC at 0.878 (range 0.823 to 0.934), the best F1 at 0.545, and train accuracy 0.902 against CV accuracy 0.898, so it barely overfits. I reject dt_entropy and dt_gini: train accuracy is 1.000, CV accuracy is 0.84, and AUC is only 0.67. I also reject rf_100: train accuracy is 1.000, CV accuracy is 0.891, and AUC is 0.851, below lr. The cost of choosing lr is that it cannot capture non-linear patterns, so it might miss interactions a boosted model finds. In exchange it is the most interpretable and the fastest to fit (about 0.007 seconds), against 0.16 seconds for rf_100 and 0.20 for gb_lr0.1.

D-3. Imbalance. I would ship class weighting. Recall rises from 0.348 to 0.758, and F1 rises from 0.455 to 0.500. It is as good as SMOTE and simpler, because it adds no synthetic rows. The cost is that accuracy drops from 0.885 to 0.791 and precision drops from 0.657 to 0.373. About 63% of contacted subscribers will not actually churn, so some outreach is wasted.

D-4. Threshold. The net-value threshold of 0.30 earns INR 27,160, and the F1-optimal threshold of 0.25 earns INR 26,700. Choosing F1 instead loses INR 460 on the 478 test subscribers. If the contact cost doubles to INR 1,000, the net value is negative at every threshold up to 0.35. The maximum moves to the top of the grid at 0.70, at INR 8,880. The best threshold may lie beyond the tested range, so a longer grid would be needed.

D-5. Coefficients.

monthly_charges_inr has a coefficient of +0.90, so higher bills push churn up. Review price-sensitive, high-bill subscribers for a retention discount or a cheaper plan.
contract_two-year has −0.56 and contract_one-year has −0.43. Offer month-to-month subscribers an upgrade to a longer contract.
The coefficients show association, not causation. They don't prove that changing a contract or a bill would stop someone leaving.

Add D-2, D-3 and D-4 rows to the trade-off ledger, citing model_comparison.csv, imbalance_comparison.csv and threshold_table.csv.
