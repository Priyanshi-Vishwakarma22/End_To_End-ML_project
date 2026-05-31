import os
import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.utils import save_object

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from src.logger import logging
from src.exception import CustomException

@dataclass
class DataTransformationConfig:
    preprocessor_obj_file_path = os.path.join("artifacts", "preprocessor.pkl")
    label_encoder_file_path = os.path.join("artifacts", "label_encoder.pkl")


class DataTransformation:
    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformer_object(self):
        try:
            logging.info("Creating preprocessing pipeline")
            
            numerical_columns = [
                'N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'
            ]
            
            # Numerical pipeline
            num_pipeline = Pipeline(
                steps=[
                    ('scaler', StandardScaler())
                ]
            )

            # Column transformer
            preprocessor = ColumnTransformer(
                transformers=[
                    ('num_pipeline', num_pipeline, numerical_columns)
                ]
            )

            return preprocessor

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):
        try:
            logging.info("Reading train and test datasets")
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Obtaining preprocessing object")
            preprocessing_obj = self.get_data_transformer_object()
            target_column_name = "label"

            # Separate input and target features
            input_feature_train_df = train_df.drop(columns=[target_column_name], axis=1)
            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(columns=[target_column_name], axis=1)
            target_feature_test_df = test_df[target_column_name]

            logging.info("Applying log transformation to skewed columns")
            skewed_cols = ['K', 'P', 'rainfall']

            # Check if columns exist
            for col in skewed_cols:
                if col in input_feature_train_df.columns:
                    input_feature_train_df[col] = np.log1p(input_feature_train_df[col])
                    input_feature_test_df[col] = np.log1p(input_feature_test_df[col])
                    logging.info(f"Applied log1p to {col}")
                else:
                    logging.warning(f"Column {col} not found in dataframe")

            logging.info("Applying label encoding")
            le = LabelEncoder()
            
            target_feature_train_df = le.fit_transform(target_feature_train_df)
            target_feature_test_df = le.transform(target_feature_test_df)

            logging.info("Applying scaling")
            input_feature_train_arr = preprocessing_obj.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessing_obj.transform(input_feature_test_df)

            # Combine features and target
            train_arr = np.c_[input_feature_train_arr, target_feature_train_df]
            test_arr = np.c_[input_feature_test_arr, target_feature_test_df]

            logging.info("Saving preprocessing objects")
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )
            
            save_object(
                file_path=self.data_transformation_config.label_encoder_file_path,
                obj=le
            )
            
            logging.info("Data transformation completed successfully")

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path,
                self.data_transformation_config.label_encoder_file_path
            )

        except Exception as e:
            logging.info("Exception occurred in data transformation")
            raise CustomException(e, sys)