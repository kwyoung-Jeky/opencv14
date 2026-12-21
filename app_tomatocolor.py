import cv2
import sys
import numpy as np


file_name = "img/tomato.png"

def getHSV(event, x, y, flags, userdata) :
    if event == cv2.EVENT_LBUTTONDOWN :
        h, s, v = userdata[y][x]
        print(f"h : {h}, s : {s}, v : {v}")

def main():
    original = cv2.imread(file_name)

    if original is None:
        print("이미지를 열 수 없습니다")
        return
    
    hsv = cv2.cvtColor(original, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0,100,100])
    upper_red1 = np.array([10,255,255])    
    lower_red2 = np.array([170,100,100])
    upper_red2 = np.array([179,255,255])  
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    red_mask = mask1 | mask2
    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    result = cv2.bitwise_and(original, original,mask=red_mask)
    
    lower_orange = np.array([10,100,100])
    upper_orange = np.array([20,255,255])

    lower_blue = np.array([90,100,100])
    upper_blue = np.array([120,255,255]) 
      
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    
    # 2. 노이즈 제거(Blur)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
    # 3. 이진화
    _, binary = cv2.threshold(blur, 240, 255, cv2.THRESH_BINARY_INV)
    
    
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
        
        if perimeter == 0 or area < 100:
            continue
        
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        
        if circularity <= 0.5 :
            continue
                
        
        cv2.drawContours(original,[cnt],-1,(0,255,0),2)       
        
    result = cv2.resize(result, None, fx = 0.5, fy = 0.5)
    cv2.imshow("Original", original)
    #cv2.imshow("Mask", red_mask)    
    #cv2.imshow("Result",result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__" :
    if len(sys.argv) > 1 :
        file_name = sys.argv[1]
        
    main()