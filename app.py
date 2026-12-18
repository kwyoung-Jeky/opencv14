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
    
    
     
    for cnt in contours:
        area =cv2.contourArea(cnt)
        if area < 10000 :
            continue    
        
    result = original.copy()
     
    
    for contour in contours:
        epsilon = 0.02 * cv2.arcLength(contour, True)
        approx=cv2.approxPolyDP(contour,epsilon,True)  
        vertices = len(approx)
        if vertices > 4:
            continue
        # for point in approx:
        #     x= point[0][0]
        #     y= point[0][1]
        #     cv2.circle(result,(x,y),5,(255,0,255),-1)
        cv2.drawContours(result, [cnt], -1,(0,0,255),2) 
        
    cv2.imshow("Result",result) 
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__" :
    if len(sys.argv) > 1 :
        file_name = sys.argv[1]
        
    main()