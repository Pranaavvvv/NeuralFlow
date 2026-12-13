# Benchmark results

Holdout scores (20% split, never used for selection or tuning). Optuna: 25 trials on the top-2 models, 5-fold CV. Single machine, `python -m benchmarks.run_benchmarks`.

| Dataset                  | Rows x cols   | Metric                 |   Dummy |   Untuned RF |   NeuralFlow | Selected model              | Auto-dropped                                                                                |   Time (s) |
|:-------------------------|:--------------|:-----------------------|--------:|-------------:|-------------:|:----------------------------|:--------------------------------------------------------------------------------------------|-----------:|
| breast_cancer            | 569 x 30      | roc_auc                |  0.5    |       0.9939 |       0.995  | SVM (tuned)                 | -                                                                                           |       96.4 |
| wine (3-class)           | 178 x 13      | f1                     |  0.2178 |       1      |       0.972  | SVM (tuned)                 | -                                                                                           |      104.7 |
| digits (10-class, 64 px) | 1,797 x 64    | accuracy               |  0.1    |       0.9722 |       0.9778 | SVM (tuned)                 | pixel_0_0 (constant), pixel_4_0 (constant), pixel_4_7 (constant)                            |      279.6 |
| diabetes (regression)    | 442 x 10      | rmse (lower is better) | 73.2225 |      54.3984 |      53.7723 | ElasticNet (tuned)          | -                                                                                           |       18.7 |
| telco churn sample       | 1,500 x 20    | f1                     |  0.4541 |       0.6583 |       0.6503 | Logistic Regression (tuned) | customerID (identifier-like)                                                                |       69.4 |
| predictive maintenance   | 1,000 x 8     | roc_auc                |  0.5    |       0.9674 |       0.9197 | XGBoost (tuned)             | Machine_ID (identifier-like), Timestamp (datetime), Failure_Type (suspected target leakage) |      173.4 |
