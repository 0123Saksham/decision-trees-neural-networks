import os
import sys
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import accuracy_score

RANDOM_STATE = 42
CV_FOLDS = 3
N_JOBS = -1  


def load_and_one_hot(train_path, val_path, test_path, target_col="result"):
    train_df = pd.read_csv(train_path)
    val_df   = pd.read_csv(val_path)
    test_df  = pd.read_csv(test_path)

    for df, name in [(train_df, 'train'), (val_df, 'val'), (test_df, 'test')]:
        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in {name} dataset")

    y_train = train_df[target_col].astype(int).values
    y_val   = val_df[target_col].astype(int).values
    y_test  = test_df[target_col].astype(int).values

    X_train_df = train_df.drop(columns=[target_col]).copy()
    X_val_df   = val_df.drop(columns=[target_col]).copy()
    X_test_df  = test_df.drop(columns=[target_col]).copy()

    all_concat = pd.concat([X_train_df, X_val_df, X_test_df], axis=0, ignore_index=True)
    all_dummies = pd.get_dummies(all_concat, drop_first=False)

    n_train = len(X_train_df)
    n_val   = len(X_val_df)
    n_test  = len(X_test_df)

    train_d = all_dummies.iloc[0:n_train].reset_index(drop=True)
    val_d   = all_dummies.iloc[n_train:n_train + n_val].reset_index(drop=True)
    test_d  = all_dummies.iloc[n_train + n_val:n_train + n_val + n_test].reset_index(drop=True)

    feature_cols = train_d.columns.tolist()

    X_train = train_d.values.astype(float)
    X_val   = val_d.values.astype(float)
    X_test  = test_d.values.astype(float)

    return X_train, y_train, X_val, y_val, X_test, y_test, feature_cols


def run_random_forest_grid_search(X_train, y_train, X_val, y_val, X_test, y_test,
                                  n_estimators_list, max_features_list, min_samples_split_list,
                                  random_state=RANDOM_STATE, cv=CV_FOLDS, n_jobs=N_JOBS, out_dir="."):
    os.makedirs(out_dir, exist_ok=True)

    base_rf = RandomForestClassifier(
        criterion='entropy',
        bootstrap=True,
        oob_score=True,
        random_state=random_state,
        n_jobs=1  
    )

    param_grid = {
        'n_estimators': n_estimators_list,
        'max_features': max_features_list,
        'min_samples_split': min_samples_split_list
    }

    print(f"Grid size: {len(n_estimators_list)} x {len(max_features_list)} x {len(min_samples_split_list)} = "
          f"{len(n_estimators_list) * len(max_features_list) * len(min_samples_split_list)} combos")
    print("Starting GridSearchCV (may take time)...")

    gs = GridSearchCV(
        estimator=base_rf,
        param_grid=param_grid,
        scoring='accuracy',
        cv=cv,
        n_jobs=n_jobs,
        verbose=2,
        refit=True,
        return_train_score=True
    )

    t0 = time.time()
    gs.fit(X_train, y_train)
    elapsed = time.time() - t0
    print(f"GridSearchCV finished in {elapsed:.1f} seconds ({elapsed/60:.2f} minutes)")

    cv_results_df = pd.DataFrame(gs.cv_results_)
    cv_results_csv = os.path.join(out_dir, "rf_grid_cv_results.csv")
    cv_results_df.to_csv(cv_results_csv, index=False)
    print(f"Saved CV results to: {cv_results_csv}")
    best_est_cv = gs.best_estimator_
    best_params_cv = gs.best_params_
    best_cv_score = gs.best_score_

    print("\nBest parameters by GridSearchCV (CV score):", best_params_cv)
    print(f"Best CV (mean) accuracy: {best_cv_score:.4f}")

    print("\nSelecting best model by explicit validation set evaluation...")

    best_val_acc = -1.0
    best_val_params = None
    best_val_model = None

    params_list = cv_results_df['params'].tolist()
    unique_params = []
    seen = set()
    for p in params_list:
        key = tuple(sorted(p.items()))
        if key in seen:
            continue
        seen.add(key)
        unique_params.append(p)

    for p in unique_params:
        rf_kwargs = dict(p)  
        rf_kwargs.update({
            'criterion': 'entropy',
            'bootstrap': True,
            'oob_score': True,
            'random_state': random_state,
            'n_jobs': 1
        })
        rf = RandomForestClassifier(**rf_kwargs)
        try:
            rf.fit(X_train, y_train)
        except Exception as e:
            print(f"Warning: training failed for params {p} with error: {e}. Skipping.")
            continue

        val_pred = rf.predict(X_val)
        val_acc = accuracy_score(y_val, val_pred)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_val_params = p
            best_val_model = rf

    if best_val_model is None:
        print("No valid model trained on validation set combos — falling back to CV best estimator.")
        best_val_model = best_est_cv
        best_val_params = best_params_cv
        best_val_acc = accuracy_score(y_val, best_val_model.predict(X_val))

    print("\nBest parameters by explicit validation evaluation:", best_val_params)
    print(f"Validation accuracy of selected model: {best_val_acc:.4f}")

    train_pred = best_val_model.predict(X_train)
    val_pred   = best_val_model.predict(X_val)
    test_pred  = best_val_model.predict(X_test)

    train_acc = accuracy_score(y_train, train_pred)
    val_acc   = accuracy_score(y_val, val_pred)
    test_acc  = accuracy_score(y_test, test_pred)

    oob_score = getattr(best_val_model, "oob_score_", None)

    model_path = os.path.join(out_dir, "rf_best_model_by_val.joblib")
    joblib.dump(best_val_model, model_path)
    print(f"Saved best-by-validation model to: {model_path}")

    result_path = os.path.join(out_dir, "result.csv")
    pd.DataFrame({"result": test_pred}).to_csv(result_path, index=False)
    print(f"Saved test predictions to: {result_path}")

    summary_df = pd.DataFrame([{
        'best_params_gridcv': str(best_params_cv),
        'best_cv_score': best_cv_score,
        'best_params_by_val': str(best_val_params),
        'val_acc_selected_model': val_acc,
        'train_acc_selected_model': train_acc,
        'test_acc_selected_model': test_acc,
        'oob_score_selected_model': (oob_score if oob_score is not None else "N/A"),
        'elapsed_sec': elapsed
    }])
    summary_path = os.path.join(out_dir, "rf_grid_search_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved summary to: {summary_path}")

    results = {
        'cv_results_df': cv_results_df,
        'best_params_cv': best_params_cv,
        'best_cv_score': best_cv_score,
        'best_params_by_val': best_val_params,
        'val_acc_selected_model': val_acc,
        'train_acc_selected_model': train_acc,
        'test_acc_selected_model': test_acc,
        'oob_score_selected_model': oob_score,
        'model_path': model_path,
        'result_csv': result_path,
        'summary_path': summary_path
    }

    return results


def main(argv):
    if len(argv) != 5:
        print("Usage: python random_forest_grid_search_submission.py <train_csv> <val_csv> <test_csv> <output_folder>")
        sys.exit(1)

    train_csv, val_csv, test_csv, output_folder = argv[1], argv[2], argv[3], argv[4]
    os.makedirs(output_folder, exist_ok=True)

    print("Loading and one-hot encoding data...")
    X_train, y_train, X_val, y_val, X_test, y_test, feat_names = load_and_one_hot(train_csv, val_csv, test_csv)
    print(f"Shapes: X_train={X_train.shape}, X_val={X_val.shape}, X_test={X_test.shape}")

    n_estimators_list = [50, 150, 250, 350]                  # 50 to 350 in steps of 100
    max_features_list  = [0.1, 0.3, 0.5, 0.7, 0.9]           # 0.1 to 0.9 step 0.2
    min_samples_split_list = [2, 4, 6, 8, 10]               # 2 to 10 step 2

    results = run_random_forest_grid_search(
        X_train, y_train, X_val, y_val, X_test, y_test,
        n_estimators_list=n_estimators_list,
        max_features_list=max_features_list,
        min_samples_split_list=min_samples_split_list,
        random_state=RANDOM_STATE,
        cv=CV_FOLDS,
        n_jobs=N_JOBS,
        out_dir=output_folder
    )

    print("\nDone. Results and test predictions saved in:", output_folder)
    return results


if __name__ == "__main__":
    main(sys.argv)
