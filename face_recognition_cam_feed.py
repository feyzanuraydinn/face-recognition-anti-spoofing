import os
import cv2
import cvzone
from cvzone.FaceDetectionModule import FaceDetector
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import ZeroPadding2D, Convolution2D, MaxPooling2D
from tensorflow.keras.layers import Dropout, Flatten, Activation
from tensorflow.keras.applications.imagenet_utils import preprocess_input
import tensorflow.keras.backend as K
from src.anti_spoof_predict import AntiSpoofPredict
from src.generate_patches import CropImage
from src.utility import parse_model_name

class FaceRecognition:
    def __init__(self, vgg_weights_path, classifier_model_path, dataset_path, anti_spoof_model_dir, use_anti_spoofing=True):
        self.vgg_face = self.load_vgg_face_model(vgg_weights_path)
        self.classifier_model = tf.keras.models.load_model(classifier_model_path)
        self.person_rep = self.load_labels(dataset_path)
        self.detector = FaceDetector(minDetectionCon=0.5, modelSelection=0)
        self.anti_spoof_model_dir = anti_spoof_model_dir
        self.use_anti_spoofing = use_anti_spoofing
        self.cap = None

    def load_vgg_face_model(self, weights_path):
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
        return Model(inputs=model.layers[0].input, outputs=model.layers[-2].output)

    def load_labels(self, dataset_path):
        people = {}
        with open('files/classes.txt', 'r') as file:
            for line in file:
                key, value = line.strip().split(': ', 1)
                people[int(key)] = value
        return people

    def test(self, image, model_dir, device_id):
        model_test = AntiSpoofPredict(device_id)
        image_cropper = CropImage()
        image = cv2.resize(image, (int(image.shape[0] * 3 / 4), image.shape[0]))
        if image.shape[1] / image.shape[0] != 3 / 4:
            return 0
        image_bbox = model_test.get_bbox(image)
        prediction = np.zeros((1, 3))
        for model_name in os.listdir(model_dir):
            h_input, w_input, model_type, scale = parse_model_name(model_name)
            param = {"org_img": image, "bbox": image_bbox, "scale": scale, "out_w": w_input, "out_h": h_input, "crop": True}
            if scale is None: param["crop"] = False
            img = image_cropper.crop(**param)
            prediction += model_test.predict(img, os.path.join(model_dir, model_name))
        label = np.argmax(prediction)
        return 1 if label == 1 and prediction[0][label] / 2 > 0.8 else 0

    def preprocess_face(self, face_img):
        face_img = cv2.resize(face_img, (224, 224))
        face_img = np.expand_dims(face_img, axis=0)
        return preprocess_input(face_img)

    def recognize(self, frame):
        frame, bboxs = self.detector.findFaces(frame, draw=False)
        if bboxs:
            bbox = bboxs[0]
            x, y, w, h = bbox["bbox"]
            if w <= 0 or h <= 0 or x < 0 or y < 0: return frame

            face_img = frame[y:y+h, x:x+w]
            face_img = self.preprocess_face(face_img)
            embed = K.eval(self.vgg_face(face_img))
            prediction = self.classifier_model.predict(embed)
            name = self.person_rep.get(np.argmax(prediction), 'Unknown')
            confidence = np.max(prediction)

            green, red = (0, 255, 0), (0, 0, 255)
            spoof_label = self.test(frame, self.anti_spoof_model_dir, 0) if self.use_anti_spoofing else None

            is_known = name != 'Unknown'
            rect_color = green if is_known else red
            text_color = green if is_known else red
            spoof_text = "Real" if spoof_label == 1 else "Fake"
            spoof_color = green if spoof_label == 1 else red

            cvzone.cornerRect(frame, (x, y, w, h), colorC=rect_color, colorR=rect_color)
            label = f"{name.upper()} {confidence:.2f}"
            cvzone.putTextRect(frame, label, (x, y - 40), scale=2, thickness=3, colorR=text_color)

            if self.use_anti_spoofing:
                cvzone.putTextRect(frame, spoof_text, (x, y), scale=2, thickness=3, colorR=spoof_color)
        return frame

    def open_camera(self):
        self.cap = cv2.VideoCapture(0)

    def close_camera(self):
        if self.cap:
            self.cap.release()
            self.cap = None

    def get_frame(self):
        if self.cap:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                return self.recognize(frame)
        return None
