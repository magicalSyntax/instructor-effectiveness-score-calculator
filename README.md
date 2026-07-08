# Instructor Effectiveness Score Calculator

A machine learning project that defines, models, and classifies instructor effectiveness in an EdTech context using batch-level learner outcome, engagement, and feedback data.

## Problem

EdTech platforms run the same course across multiple batches, often taught by different instructors — and the same instructor may teach multiple batches or courses over time. This project explores how instructor effectiveness can be estimated from available data, given that no single ground-truth label for "effectiveness" exists.

There is no predefined formula for effectiveness in this problem — a core part of the project is defining a reasonable, justifiable scoring approach and being transparent about its assumptions and limitations.

## Dataset

Each row represents one course batch, with columns covering:

- **Identifiers:** `batch_id`, `instructor_id`, `course_id`
- **Learner outcomes:** `completion_rate`, `dropout_rate`, `avg_score_improvement`, `avg_quiz_score`
- **Engagement:** `avg_watch_time`, `assignment_submission_rate`, `forum_activity_rate`
- **Feedback:** `avg_feedback_score`, `feedback_response_rate`

Multiple rows can belong to the same instructor, since instructors teach multiple batches.

## Approach

1. **Exploratory Data Analysis** — examined distributions, correlations, and relationships across all metrics (e.g., `completion_rate` and `dropout_rate` are near-perfect complements; several engagement/feedback metrics show a ceiling effect near their maximum values).

2. **Defining Instructor Effectiveness** — built a weighted composite score from five components (`completion_rate`, `avg_score_improvement`, `avg_quiz_score`, `avg_feedback_score`, `assignment_submission_rate`), each min-max normalized before weighting to avoid scale bias. Outcome metrics were weighted higher than engagement metrics, since they most directly reflect learning.

3. **Aggregating Batch Data to Instructor Level** — grouped batches by `instructor_id` and averaged the normalized components, since every instructor in this dataset had a healthy number of batches (7–31), avoiding the small-sample instability that can affect low-batch instructors.

4. **Effectiveness Tiers** — converted the composite score into Low / Medium / High tiers using a 25/50/25 percentile split (biasing toward a larger "Medium" band), since the score distribution was unimodal with no natural breakpoints.

5. **Model Building** — trained a multinomial Logistic Regression classifier to predict effectiveness tier. To avoid data leakage, the model uses only features that were *not* part of the effectiveness score formula (`avg_watch_time`, `forum_activity_rate`, `feedback_response_rate`, `batch_count`), rather than reusing the same components the score was built from.

6. **Evaluation** — assessed with a confusion matrix and per-class precision/recall/F1, given class imbalance across tiers, rather than relying on overall accuracy alone.

7. **Interpretation** — examined model coefficients to identify which features most influenced predicted effectiveness tier, and discussed confounding variables, real-world failure modes, and the ethical limits of using such a model for performance evaluation.

## Tech Stack

- Python
- pandas, numpy
- scikit-learn
- matplotlib, seaborn

## Key Findings

- Feedback response rate, forum activity, and average watch time were the strongest predictors of effectiveness tier — despite not being part of the original scoring formula — suggesting engagement and effectiveness are correlated, though not necessarily causally linked.
- Number of batches taught (`batch_count`) showed negligible influence on effectiveness tier.
- The model performs best at identifying High-tier instructors, but under-identifies Low-tier instructors (lower recall), a limitation worth accounting for in any real-world application.

## Limitations

This project treats correlation between engagement/outcome metrics and instructor effectiveness as informative, not causal. Several variables (e.g., completion rate, feedback score) may be confounded by course difficulty, learner motivation, or cohort composition rather than purely reflecting instructor skill. As such, this model is best suited as a diagnostic or coaching signal rather than a tool for high-stakes decisions like compensation or performance evaluation.

## Notebook

See `instructor-effectiveness-score-calculator.ipynb` for the full analysis, code, visualizations, and written reasoning at each step.
