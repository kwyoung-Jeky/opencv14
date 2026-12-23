import cv2

cap = cv2.VideoCapture(0)


if not cap.isOpened():
    print("Web Cap Open Failed")
    exit()
    
while True:
    ret, frame = cap.read()
    
    if not ret:
        break
    
    cv2.imshow("Face Detection", frame)
    
    if cv2.waitKey(1) == 27:
        break
cap.release()
cv2.destroyAllWindows()