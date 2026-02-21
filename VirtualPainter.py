import cv2
import numpy as np
import time
import os 
import HandTrackingModule as htm


brushThickness = 15
eraserThickness = 200
xp, yp = 0, 0

folderPath = "/Users/shivampankajyadav/Desktop/Open CV/Hand Tracking Module/Header"
mylist = os.listdir(folderPath)
print(mylist)
overlayList = []
for imPath in mylist:
    if imPath.lower().endswith(('.png', '.jpg', '.jpeg')):  # ignore non-images like .DS_Store
        image = cv2.imread(f'{folderPath}/{imPath}')
        if image is not None:
            image = cv2.resize(image, (1280, 125))
            overlayList.append(image)
print(len(overlayList))

header = overlayList[0]
drawColor = (255, 0, 255)
brushThickness = 15
eraserThickness = 50

cap = cv2.VideoCapture(0)
cap.set(3, 1280)
cap.set(4, 720)

imgCanvas = np.zeros((720, 1280, 3), np.uint8)

detector = htm.handDetector(detectionCon=0.85)

while True:
    #1.Import image
    success, img = cap.read()
    img = cv2.flip(img, 1)
    #2.Find hand Landmarks
    img = detector.findHands(img)
    lmlist = detector.findPosition(img, draw=False)
    if len(lmlist) != 0:
        #tip of index and middle finger
        x1, y1 = lmlist[8][1:]  #index finger
        x2, y2 = lmlist[12][1:]  #middle finger

        #3.check which fingers are up
        fingers = detector.fingersUp()

        #4. If selection mode - two fingers are up
        if fingers[1] and fingers[2]:
            xp, yp = 0, 0   # reset so no unwanted line
            cv2.rectangle(img, (x1, y1-25), (x2, y2+25), (255, 0, 255), cv2.FILLED)
            print("Selection Mode")

            # ✅ now safe, since x1,y1 are already defined inside hand detection block
            if y1 < 125:
                if 250 < x1 < 450 and len(overlayList) > 0:
                    header = overlayList[0]
                    drawColor = (255, 0, 255)   # Pink
                elif 550 < x1 < 750 and len(overlayList) > 1:
                    header = overlayList[1]
                    drawColor = (255, 0, 0)     # Blue
                elif 800 < x1 < 950 and len(overlayList) > 2:
                    header = overlayList[2]
                    drawColor = (0, 255, 0)     # Green
                elif 1050 < x1 < 1200 and len(overlayList) > 3:
                    header = overlayList[3]
                    drawColor = (0, 0, 0)       # Eraser

        #5. If drawing mode - Index finger is up
        if fingers[1] and not fingers[2]:
            cv2.circle(img, (x1, y1), 25, (255, 0, 255), cv2.FILLED) 
            print("Drawing Mode")
            if xp == 0 and yp == 0:
                xp, yp = x1, y1
            if drawColor == (0, 0, 0):
                cv2.line(img, (xp, yp), (x1, y1), drawColor, eraserThickness)
                cv2.line(imgCanvas, (xp, yp), (x1, y1), drawColor, eraserThickness)
            else:
                cv2.line(img, (xp, yp), (x1, y1), drawColor, brushThickness)
                cv2.line(imgCanvas, (xp, yp), (x1, y1), drawColor, brushThickness)

            xp, yp = x1, y1

    imgGray = cv2.cvtColor(imgCanvas, cv2.COLOR_BGR2GRAY)
    _, imgInv = cv2.threshold(imgGray, 50, 255, cv2.THRESH_BINARY_INV)
    imgInv = cv2.cvtColor(imgInv, cv2.COLOR_GRAY2BGR)
    img = cv2.bitwise_and(img, imgInv)
    img = cv2.bitwise_or(img, imgCanvas)



    #setting the header image
    img[0:125, 0:1280] = header
    #img=cv2.addWeighted(img,0.5,imgCanvas,0.5,0)
    cv2.imshow("Image", img)
    cv2.imshow("Canvas", imgCanvas)
    cv2.imshow("Inv", imgInv)

    # ✅ Exit on ESC key
    if cv2.waitKey(1) & 0xFF == 27:  # 27 is ESC key
        break

cap.release()
cv2.destroyAllWindows()