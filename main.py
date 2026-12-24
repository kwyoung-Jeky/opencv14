# from rps import game

# # main.py 파일을 실행하면, game 메뉴 출력
# # 1. 가위바위보 사진찍기
# # 2. train/test set 분류
# # 3. 모델 학습
# # 4. 가위 바위보 게임 시작

# # => 사용자가 1~4중에 실행하고자 하는 메뉴 선택시 해당 기능을 실행하도록
# game.main()

from rps import *
#from test import test_match
def main():

    while True:
        choice = game.show_menu()

        match choice:
            case "1": capture.run()
            case "2": prepare_dataset.run()
            case "3": train.run()
            case "4": game.run()
            case "7": model_transfer.run()
            case "8": train_transfer.run()
            case "9": evaluate.run()
            case "0": break
            case _: print("잘못된 메뉴입니다.")
    

if __name__ == "__main__":
    # x,y = map(int, input("x,y 좌표 입력: ").split(","))
    # print(test_match( (x,y) ))
     main()
