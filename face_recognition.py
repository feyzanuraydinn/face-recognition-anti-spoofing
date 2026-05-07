import os
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import ZeroPadding2D, Convolution2D, MaxPooling2D
from tensorflow.keras.layers import Dropout, Flatten, Activation
from tensorflow.keras.applications.imagenet_utils import preprocess_input
import tensorflow.keras.backend as K
from cvzone.FaceDetectionModule import FaceDetector
import warnings
import time
from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name
warnings.filterwarnings('ignore')

class FaceRecognition:
    def __init__(self, vgg_weights_path, classifier_model_path, classes_path, anti_spoof_model_dir):
        self.detector = FaceDetector(minDetectionCon=0.5, modelSelection=0)
        
        self.vgg_face = self.load_vgg_face(vgg_weights_path)
        self.classifier_model = tf.keras.models.load_model(classifier_model_path)
        self.person_rep = self.load_labels(classes_path)
        self.anti_spoof_model_dir = anti_spoof_model_dir
        
        self.cap = None

    def load_vgg_face(self, weights_path):
        model = Sequential()
        model.add(ZeroPadding2D((1, 1), input_shape=(224, 224, 3)))
        model.add(Convolution2D(64, (3, 3), activation='relu'))
        model.add(ZeroPadding2D((1, 1)))
        model.add(Convolution2D(64, (3, 3), activation='relu'))
        model.add(MaxPooling2D((2, 2), strides=(2, 2)))
        model.add(ZeroPadding2D((1, 1)))
        model.add(Convolution2D(128, (3, 3), activation='relu'))
        model.add(ZeroPadding2D((1, 1)))
        model.add(Convolution2D(128, (3, 3), activation='relu'))
        model.add(MaxPooling2D((2, 2), strides=(2, 2)))
        model.add(ZeroPadding2D((1, 1)))
        model.add(Convolution2D(256, (3, 3), activation='relu'))
        model.add(ZeroPadding2D((1, 1)))
        model.add(Convolution2D(256, (3, 3), activation='relu'))
        model.add(ZeroPadding2D((1, 1)))
        model.add(Convolution2D(256, (3, 3), activation='relu'))
        model.add(MaxPooling2D((2, 2), strides=(2, 2)))
        model.add(ZeroPadding2D((1, 1)))
        model.add(Convolution2D(512, (3, 3), activation='relu'))
        model.add(ZeroPadding2D((1, 1)))
        model.add(Convolution2D(512, (3, 3), activation='relu'))
        model.add(ZeroPadding2D((1, 1)))
        model.add(Convolution2D(512, (3, 3), activation='relu'))
        model.add(MaxPooling2D((2, 2), strides=(2, 2)))
        model.add(ZeroPadding2D((1, 1)))
        model.add(Convolution2D(512, (3, 3), activation='relu'))
        model.add(ZeroPadding2D((1, 1)))
        model.add(Convolution2D(512, (3, 3), activation='relu'))
        model.add(ZeroPadding2D((1, 1)))
        model.add(Convolution2D(512, (3, 3), activation='relu'))
        model.add(MaxPooling2D((2, 2), strides=(2, 2)))
        model.add(Convolution2D(4096, (7, 7), activation='relu'))
        model.add(Dropout(0.5))
        model.add(Convolution2D(4096, (1, 1), activation='relu'))
        model.add(Dropout(0.5))
        model.add(Convolution2D(2622, (1, 1)))
        model.add(Flatten())
        model.add(Activation('softmax'))

        model.load_weights(weights_path)
        vgg_face = Model(inputs=model.layers[0].input, outputs=model.layers[-2].output)
        return vgg_face

    def load_labels(self, classes_path):
        people = {}
        with open(classes_path, 'r') as file:
            for line in file:
                key, value = line.strip().split(': ', 1)
                people[int(key)] = value
        return people

    def open_camera(self):
        self.cap = cv2.VideoCapture(0)

    def close_camera(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def get_frame(self):
        if self.cap is not None:
            ret, frame = self.cap.read()
            if ret:
                return frame
        return None

    def detect_and_recognize(self, frame):
        frame, bboxs = self.detector.findFaces(frame, draw=False)
        if bboxs:
            bbox = bboxs[0]
            x, y, w, h = bbox["bbox"]
            if w > 0 and h > 0 and x >= 0 and y >= 0:
                face_img = frame[y:y+h, x:x+w]
                face_img = cv2.resize(face_img, (224, 224))
                face_img = np.expand_dims(face_img, axis=0)
                face_img = preprocess_input(face_img)

                img_encode = self.vgg_face(face_img)
                embed = K.eval(img_encode)
                person = self.classifier_model.predict(embed)
                name = self.person_rep[np.argmax(person)]
                confidence = np.max(person)
                
                return name, confidence, (x, y, w, h)
        return None, None, None

    def test_spoofing(self, frame):
        return self.test(
            image=frame,
            model_dir=self.anti_spoof_model_dir,
            device_id=0
        )
    
    def check_image(self, image):
        height, width, channel = image.shape
        if width / height != 3 / 4:
            return False
        else:
            return True

    def test(self, image, model_dir, device_id):
        model_test = AntiSpoofPredict(device_id)
        image_cropper = CropImage()
        image = cv2.resize(image, (int(image.shape[0] * 3 / 4), image.shape[0]))
        result = self.check_image(image)
        if result is False:
            return
        image_bbox = model_test.get_bbox(image)
        prediction = np.zeros((1, 3))
        test_speed = 0
        # sum the prediction from single model's result
        for model_name in os.listdir(model_dir):
            h_input, w_input, model_type, scale = parse_model_name(model_name)
            param = {
                "org_img": image,
                "bbox": image_bbox,
                "scale": scale,
                "out_w": w_input,
                "out_h": h_input,
                "crop": True,
            }
            if scale is None:
                param["crop"] = False
            img = image_cropper.crop(**param)
            start = time.time()
            prediction += model_test.predict(img, os.path.join(model_dir, model_name))
            test_speed += time.time() - start

        label = np.argmax(prediction)
        value = prediction[0][label] / 2
        # 0 == fake, 1 == real, 2 == fake

        threshold = 0.8

        if label == 1 and value > threshold:
            return 1
        elif label == 1 and value < threshold:
            return 0
        else: 
            return label