import cv2
import sys
import numpy as np

file_name = "img/shape.png"

def main():
    original = cv2.imread(file_name)
    if original is None:
        print("이미지를 열 수 없습니다")
        return
    
    gray = cv2.cvtColor(original,cv2.COLOR_BGR2GRAY)
    
    blur = cv2.GaussianBlur(gray, (5,5),0)
    
    _, binary = cv2.threshold(blur,240 ,255, cv2.THRESH_BINARY_INV)
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    result = original.copy()
     
    for cnt in contours:
        area =cv2.contourArea(cnt)
        if area < 3000 :
            continue    
        
    
    cv2.drawContours(result, [cnt], -1,(0,0,255),2)    
    cv2.imshow("Result",result) 
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__" :
    if len(sys.argv) > 1 :
        file_name = sys.argv[1]
        
    main()