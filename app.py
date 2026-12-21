import cv2
import sys
import numpy as np

file_name = "video/shapes_movement.mp4"

def main():
    cap = cv2.VideoCapture(file_name)

    if not cap.isOpened():
        print("동영상을 열수 없습니다")
        exit()
        
    lower_Blue = np.array([90, 50, 50])
    upper_Blue = np.array([130, 255, 255])
        
    prev_centers = []  # 이전 프레임의 중심 좌표를 저장할 리스트

    while True:        
        
        # 프레임 한 장 읽어오기
        ret, frame = cap.read()
    
        if not ret:
            break
            
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)           
                    
        mask = cv2.inRange(hsv, lower_Blue, upper_Blue)             
                
        # 중심 좌표 추출
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, binary = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        current_objects = []  # 현재 프레임의 중심 좌표를 저장할 리스트
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 500:
                continue
            
            cv2.drawContours(frame, [contour], -1, (0, 0, 255), 2)
            
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if len(approx) < 3:
                continue
            
            x,y,w,h = cv2.boundingRect(contour)
            cx = x + w // 2
            cy = y + h // 2
            
            current_objects.append((x, y, w, h, cx, cy))
            
        for x,y,w,h,cx,cy in current_objects:
            is_right_moving = False
            for pcx, pcy in prev_centers:
                distance = abs(cx- pcx) + abs(cy - pcy)
                if distance < 80 :
                    if cx > pcx:
                        is_right_moving = True
                    break
            if is_right_moving:
                cv2.rectangle(frame, (x,y), (x+w, y+h), (0, 0, 255), 2)
        
        prev_centers = [(cx,cy) for _,_,_,_, cx,cy in current_objects]
        
        cv2.imshow("Moving Objects", frame)
        if cv2.waitKey(30) == 27:  # ESC 키를 누르면 종료
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
if __name__ == "__main__":
    if len(sys.argv) > 1:
        try:
            file_name = int(sys.argv[1])
        except ValueError:
            print("실행인자는 숫자가 아니다.")
            file_name = sys.argv[1]
    # if len(sys.argv) > 1:
    #     # 0,1,2 숫자 입력
    #     if sys.argv[1].isdigit():
    #         file_name = int(sys.argv[1])
    #     else:
    #         file_name = sys.argv[1]
        
    main()