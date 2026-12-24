print(__name__)

# 패키지 초기화 : 초기설정, 전역 상수 정의, 설정 로딩, 로그 출력등
VERSION = 0.1

# 하위 모듈 import 및 연결 : 패키지 import시 어떤 하위 모듈을 붙여 줄지 결정
from . import game,capture,evaluate,prepare_dataset,train,train_transfer,model_transfer

# 공개 범위 설정
__all__ =[
    "game",
    "capture",
    "prepare_dataset",
    "train",
    "evaluate",
    "train_transfer",
    "model_transfer"
    ]