import cv2
import os

video=cv2.VideoCapture(0)

cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
facedetect=cv2.CascadeClassifier(cascade_path)

count=0

nameID=str(input("Enter Your Name: ")).lower()

script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
path = os.path.join(project_root, 'images', nameID)

isExist = os.path.exists(path)

if isExist:
	print("Name Already Taken")
	nameID=str(input("Enter Your Name Again: "))
else:
	os.makedirs(path)

while True:
	ret,frame=video.read()
	faces=facedetect.detectMultiScale(frame,1.3, 5)
	for x,y,w,h in faces:
		count=count+1
		name = os.path.join(path, str(count) + '.jpg')
		print("Creating Images........." + name)
		cv2.imwrite(name, frame[y:y+h,x:x+w])
		cv2.rectangle(frame, (x,y), (x+w, y+h), (0,255,0), 3)
	cv2.imshow("WindowFrame", frame)
	cv2.waitKey(1)
	if count>500:
		print("Data collection completed.")
		break
video.release()
cv2.destroyAllWindows()