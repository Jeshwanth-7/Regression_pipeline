import yaml

from src.data_loader import DataLoader
from src.feature_generator import FeatureGenerator
from src.feature_set_builder import FeatureSetBuilder
from src.split_manager import SplitManager
from src.selector_manager import SelectorManager
from src.algorithm_manager import AlgorithmManager
from src.metrics_manager import MetricsManager
from src.result_logger import ResultLogger
from src.cv_manager import CVManager
from src.experiment_manager import ExperimentManager
from src.preprocessor import Preprocessor


def main():

    with open("configs/config.yaml", "r") as file:
        config = yaml.safe_load(file)

    loader = DataLoader(
        dataset_path=config["dataset_path"],
        smiles_column=config["smiles_column"],
        target_column=config["target_column"],
    )

    df, smiles, y = loader.load_data()

    preprocessor = Preprocessor(
        df=df,
        smiles_column=config["smiles_column"],
        target_column=config["target_column"],
    )
    df = preprocessor.preprocess(
        remove_salts=False
    )  # Set remove_salts to True if you want to remove salts

    feature_generator = FeatureGenerator(
        df=df,
        smiles_column=config["smiles_column"],
    )

    mols, clean_df = feature_generator.generate_all()

    y = clean_df[config["target_column"]]

    feature_builder = FeatureSetBuilder(config["feature_sets"])

    split_manager = SplitManager(
        test_size=config["test_size"],
        random_state=config["random_state"],
    )

    selector_manager = SelectorManager()

    algorithm_manager = AlgorithmManager()

    metrics_manager = MetricsManager()

    experiment_manager = ExperimentManager()

    cv_manager = CVManager(n_splits=config["cv_folds"])

    result_logger = ResultLogger()

    # experiment_manager = ExperimentManager()

    for feature_set_name in config["feature_sets"]:

        feature_set = feature_builder.build_feature_set(feature_set_name)
        import os
        import joblib

        os.makedirs("artifacts/feature_sets", exist_ok=True)
        joblib.dump(feature_set, f"artifacts/feature_sets/{feature_set_name}.pkl")
        joblib.dump(
            list(feature_set.columns),
            f"artifacts/feature_sets/{feature_set_name}_columns.pkl",
        )  # Save column names
        for split_name in config["splits"]:

            if split_name == "random":

                X_train, X_test, y_train, y_test = split_manager.random_split(
                    feature_set,
                    y,
                )

            elif split_name == "stratified":

                X_train, X_test, y_train, y_test = split_manager.stratified_split(
                    feature_set,
                    y,
                )

            elif split_name == "butina":

                X_train, X_test, y_train, y_test = split_manager.butina_split(
                    feature_set,
                    y,
                    mols,
                )
            elif split_name == "umap":
                X_train, X_test, y_train, y_test = split_manager.umap_split(
                    feature_set,
                    y,
                )
            else:
                continue

            print(
                f"\nSplit: {split_name} | Train Shape: {X_train.shape} | Test Shape: {X_test.shape}"
            )

            split_manager.save_split(
                X_train,
                X_test,
                y_train,
                y_test,
                split_name,
            )

            for selector_name in config["selectors"]:

                if selector_name == "No_Selection":

                    X_train_selected, X_test_selected = selector_manager.no_selection(
                        X_train,
                        X_test,
                    )

                elif selector_name == "Variance_0.01":

                    X_train_selected, X_test_selected = (
                        selector_manager.variance_selection(
                            X_train,
                            X_test,
                            threshold=0.01,
                        )
                    )
                elif selector_name == "Corr_0.95":
                    X_train_selected, X_test_selected = (
                        selector_manager.correlation_selection(
                            X_train,
                            X_test,
                            threshold=0.95,
                        )
                    )
                elif selector_name == "KBest_200":
                    X_train_selected, X_test_selected = (
                        selector_manager.kbest_selection(
                            X_train,
                            X_test,
                            y_train,
                            k=200,
                        )
                    )
                elif selector_name == "KBest_500":
                    X_train_selected, X_test_selected = (
                        selector_manager.kbest_selection(
                            X_train,
                            X_test,
                            y_train,
                            k=500,
                        )
                    )
                elif selector_name == "KBest_1000":

                    X_train_selected, X_test_selected = (
                        selector_manager.kbest_selection(
                            X_train,
                            X_test,
                            y_train,
                            k=1000,
                        )
                    )
                elif selector_name == "MI_200":

                    X_train_selected, X_test_selected = selector_manager.mi_selection(
                        X_train,
                        X_test,
                        y_train,
                        k=200,
                    )

                elif selector_name == "MI_500":

                    X_train_selected, X_test_selected = selector_manager.mi_selection(
                        X_train,
                        X_test,
                        y_train,
                        k=500,
                    )

                elif selector_name == "MI_1000":

                    X_train_selected, X_test_selected = selector_manager.mi_selection(
                        X_train,
                        X_test,
                        y_train,
                        k=1000,
                    )
                elif selector_name == "RFE_200":
                    X_train_selected, X_test_selected = selector_manager.rfe_selection(
                        X_train, X_test, y_train, k=200
                    )

                elif selector_name == "RFE_500":
                    X_train_selected, X_test_selected = selector_manager.rfe_selection(
                        X_train, X_test, y_train, k=500
                    )

                elif selector_name == "RFECV":
                    X_train_selected, X_test_selected = (
                        selector_manager.rfecv_selection(X_train, X_test, y_train)
                    )

                elif selector_name == "Lasso":
                    X_train_selected, X_test_selected = (
                        selector_manager.lasso_selection(X_train, X_test, y_train)
                    )

                elif selector_name == "RF_500":
                    X_train_selected, X_test_selected = selector_manager.rf_selection(
                        X_train, X_test, y_train, k=500
                    )

                elif selector_name == "RF_1000":
                    X_train_selected, X_test_selected = selector_manager.rf_selection(
                        X_train, X_test, y_train, k=1000
                    )

                elif selector_name == "XGB_500":
                    X_train_selected, X_test_selected = selector_manager.xgb_selection(
                        X_train, X_test, y_train, k=500
                    )

                elif selector_name == "XGB_1000":
                    X_train_selected, X_test_selected = selector_manager.xgb_selection(
                        X_train, X_test, y_train, k=1000
                    )

                elif selector_name == "LGBM_500":
                    X_train_selected, X_test_selected = selector_manager.lgbm_selection(
                        X_train, X_test, y_train, k=500
                    )

                elif selector_name == "LGBM_1000":
                    X_train_selected, X_test_selected = selector_manager.lgbm_selection(
                        X_train, X_test, y_train, k=1000
                    )

                elif selector_name == "CAT_500":
                    X_train_selected, X_test_selected = selector_manager.cat_selection(
                        X_train, X_test, y_train, k=500
                    )

                elif selector_name == "CAT_1000":
                    X_train_selected, X_test_selected = selector_manager.cat_selection(
                        X_train, X_test, y_train, k=1000
                    )

                elif selector_name == "Variance_KBest_500":
                    X_train_selected, X_test_selected = (
                        selector_manager.variance_kbest_selection(
                            X_train,
                            X_test,
                            y_train,
                            threshold=0.01,
                            k=500,
                        )
                    )

                elif selector_name == "Variance_KBest_1000":
                    X_train_selected, X_test_selected = (
                        selector_manager.variance_kbest_selection(
                            X_train,
                            X_test,
                            y_train,
                            threshold=0.01,
                            k=1000,
                        )
                    )

                elif selector_name == "Variance_MI_500":
                    X_train_selected, X_test_selected = (
                        selector_manager.variance_mi_selection(
                            X_train,
                            X_test,
                            y_train,
                            threshold=0.01,
                            k=500,
                        )
                    )
                elif selector_name == "Variance_MI_1000":
                    X_train_selected, X_test_selected = (
                        selector_manager.variance_mi_selection(
                            X_train,
                            X_test,
                            y_train,
                            threshold=0.01,
                            k=1000,
                        )
                    )
                else:
                    continue

                for algorithm_name in config["algorithms"]:

                    if algorithm_name == "RandomForest":

                        model = algorithm_manager.random_forest()

                    elif algorithm_name == "ExtraTrees":

                        model = algorithm_manager.extra_trees()

                    elif algorithm_name == "LightGBM":

                        model = algorithm_manager.lightgbm()

                    elif algorithm_name == "XGBoost":

                        model = algorithm_manager.xgboost()

                    elif algorithm_name == "CatBoost":

                        model = algorithm_manager.catboost()

                    elif algorithm_name == "SVR":

                        model = algorithm_manager.svr()

                    elif algorithm_name == "GradientBoosting":

                        model = algorithm_manager.gradient_boosting()

                    elif algorithm_name == "HistGradientBoosting":

                        model = algorithm_manager.hist_gradient_boosting()
                    elif algorithm_name == "ElasticNet":

                        model = algorithm_manager.elasticnet()

                    elif algorithm_name == "KNN":

                        model = algorithm_manager.knn()

                    elif algorithm_name == "KernelRidge":

                        model = algorithm_manager.kernel_ridge()

                    elif algorithm_name == "DecisionTree":

                        model = algorithm_manager.decision_tree()
                    elif algorithm_name == "ExtraTree":

                        model = algorithm_manager.extra_tree()

                    elif algorithm_name == "MLP":

                        model = algorithm_manager.mlp()

                    else:
                        continue

                    cv_results = cv_manager.evaluate(model, X_train_selected, y_train)
                    model.fit(
                        X_train_selected,
                        y_train,
                    )
                    train_predictions = model.predict(X_train_selected)

                    train_metrics = metrics_manager.regression_metrics(
                        y_train,
                        train_predictions,
                    )
                    predictions = model.predict(X_test_selected)

                    test_metrics = metrics_manager.regression_metrics(
                        y_test,
                        predictions,
                    )

                    result_logger.add_result(
                        {
                            "Experiment_ID": experiment_manager.next_experiment(),
                            # "Timestamp": experiment_manager.timestamp(),
                            "Feature_Set": feature_set_name,
                            "Split": split_name,
                            "Feature_Selector": selector_name,
                            "Algorithm": algorithm_name,
                            "Feature_Count_Before": X_train.shape[1],
                            "Feature_Count_After": X_train_selected.shape[1],
                            "CV_Mean_R2": cv_results["CV_Mean_R2"],
                            "CV_Std_R2": cv_results["CV_Std_R2"],
                            "Train_R2": train_metrics["R2"],
                            "Train_MAE": train_metrics["MAE"],
                            "Train_RMSE": train_metrics["RMSE"],
                            "Test_R2": test_metrics["R2"],
                            "Test_MAE": test_metrics["MAE"],
                            "Test_RMSE": test_metrics["RMSE"],
                        }
                    )

                    print(
                        f"\n{feature_set_name} | "
                        f"{split_name} | "
                        f"{selector_name} | "
                        f"{algorithm_name}"
                    )

                    print(f"Features Before : {X_train.shape[1]}")

                    print(f"Features After : {X_train_selected.shape[1]}")
                    print(f"CV Mean R2 : {cv_results['CV_Mean_R2']:.4f}")
                    print(f"CV Std R2 : {cv_results['CV_Std_R2']:.4f}")
                    print(f"Train R2 : {train_metrics['R2']:.4f}")
                    print(f"Train MAE : {train_metrics['MAE']:.4f}")
                    print(f"Train RMSE : {train_metrics['RMSE']:.4f}")
                    print(f"Test R2 : {test_metrics['R2']:.4f}")
                    print(f"Test MAE : {test_metrics['MAE']:.4f}")
                    print(f"Test RMSE : {test_metrics['RMSE']:.4f}")

    print(f"\nPreprocessed Rows : {len(df)}")
    print(f"Valid Molecules : {len(mols)}")
    print(f"Clean Dataset Rows : {len(clean_df)}")

    result_logger.save_results()

    print("\nResults saved successfully")


if __name__ == "__main__":
    main()
