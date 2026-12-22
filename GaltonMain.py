import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def load_data(path:str) -> pd.DataFrame:
    """
    전처리 완료된 CSV 로드

    Args:
        path (str): 대상 CSV 파일 경로

    Returns:
        pd.DataFrame: 로드한 데이터
    """
    return pd.read_csv(path)

def split_data(df:pd.DataFrame) -> tuple:
    """
    x / y 분리 + train / test split
    """
    X = df.drop(columns=["childHeight"])
    y = df["childHeight"]    
    
    return train_test_split(X, y, test_size=0.2, random_state=42)

def build_pipeline():
    """
    인코딩 + 스케일링 + 모델을 하나로 묶은 Pipeline 생성
    """
    categorical_features = ['gender']
    numerical_features = ['father', 'mother']
    
    preprocess=ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features),
            ('num', StandardScaler(), numerical_features)
        ]
    )
    
    pipeline = Pipeline(steps=[
        ('preprocess', preprocess),
        ('classifier', LinearRegression())
    ])
    
    return pipeline

def train_model(model, X_train, y_train) -> Pipeline:
    """
    모델 훈련
    """
    model.fit(X_train, y_train)
    return model

def evaluate_model(model:Pipeline, X_test:pd.DataFrame, y_test:pd.Series) -> None:
    """
    모델 평가
    
    y_pred = model.predict(X_test)
    
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report")
    print(classification_report(y_test, y_pred))
    """
    # 예측
    y_pred = model.predict(X_test)
    
    # 평가
    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, y_pred)
    
    print("MAE:", mae)
    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R2:", r2)

def save_model(model:Pipeline, model_path:str) -> None:
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"[OK] Saved model -> {model_path}")

def main() :
    """
    전체 실행 흐름
    """
    #1. 데이터 로드
    df = load_data("dataset/Galton_preprocessed.csv")
    
    #2. 데이터 분리
    X_train, X_test, y_train, y_test = split_data(df)
    
    #3. 파이프라인 생성
    model = build_pipeline()
    
    #4.  학습
    model = train_model(model, X_train, y_train)
    
    #5.  평가
    evaluate_model(model, X_test, y_test)
    
    #6. 저장
    save_model(model, "model/Galton_pipeline.joblib")

if __name__ == "__main__":
    main()