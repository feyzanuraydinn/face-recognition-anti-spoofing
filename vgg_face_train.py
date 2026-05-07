# Use this script to train your own face recognition model
import os
import numpy as np
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.imagenet_utils import preprocess_input
import tensorflow.keras.backend as K
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import ZeroPadding2D, Convolution2D, MaxPooling2D, Dense, Dropout, Activation, Flatten, BatchNormalization
import tensorflow as tf

os.environ['KERAS_BACKEND'] = 'tensorflow'

def get_vgg_face_model():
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

    # Load pre-trained weights
    model.load_weights('models/pre_trained_models/vgg_face_weights.h5')

    # Remove last softmax layer
    vgg_face = Model(inputs=model.layers[0].input, outputs=model.layers[-2].output)

    return vgg_face

def prepare_data(data_type, person_folders, path, vgg_face):
    x_data = []
    y_data = []
    person_rep = {}

    for i, person in enumerate(person_folders):
        person_rep[i] = person
        print(f'Extracting {data_type} folder: {person}')
        person_path = os.path.join(path, data_type, person)
        if not os.path.isdir(person_path):
            continue
        image_names = os.listdir(person_path)
        for image_name in image_names:
            img_path = os.path.join(person_path, image_name)
            img = load_img(img_path, target_size=(224, 224))
            img = img_to_array(img)
            img = np.expand_dims(img, axis=0)
            img = preprocess_input(img)
            img_encode = vgg_face(img)
            x_data.append(np.squeeze(K.eval(img_encode)).tolist())
            y_data.append(i)

    return np.array(x_data), np.array(y_data), person_rep

# Define dataset path
path = 'dataset'
train_dir = os.path.join(path, 'train')
val_dir = os.path.join(path, 'val')
classes_txt_path = 'files/classes.txt'

# Create classes.txt from train folders
person_folders = sorted([
    name for name in os.listdir(train_dir)
    if os.path.isdir(os.path.join(train_dir, name))
])

# Write classes.txt
os.makedirs(os.path.dirname(classes_txt_path), exist_ok=True)
with open(classes_txt_path, 'w', encoding='utf-8') as f:
    for idx, name in enumerate(person_folders):
        f.write(f"{idx}: {name}\n")
print(f"[INFO] classes.txt created with {len(person_folders)} classes.")

# Load VGG Face model
vgg_face = get_vgg_face_model()

# Prepare train and val data
x_train, y_train, person_rep_train = prepare_data('train', person_folders, path, vgg_face)
x_test, y_test, person_rep_test = prepare_data('val', person_folders, path, vgg_face)

# Classification Model
classifier_model = Sequential()
classifier_model.add(Dense(units=100, input_dim=x_train.shape[1], kernel_initializer='glorot_uniform'))
classifier_model.add(BatchNormalization())
classifier_model.add(Activation('tanh'))
classifier_model.add(Dropout(0.3))
classifier_model.add(Dense(units=10, kernel_initializer='glorot_uniform'))
classifier_model.add(BatchNormalization())
classifier_model.add(Activation('tanh'))
classifier_model.add(Dropout(0.2))
classifier_model.add(Dense(units=len(person_folders), kernel_initializer='he_uniform'))
classifier_model.add(Activation('softmax'))
classifier_model.compile(loss='sparse_categorical_crossentropy', optimizer='nadam', metrics=['accuracy'])

# Train model
classifier_model.fit(x_train, y_train, epochs=100, validation_data=(x_test, y_test))

# Save model
output_model_path = 'models/my_trained_models/face_classifier_model_79p_20k_unknown.h5'
tf.keras.models.save_model(classifier_model, output_model_path)
print(f"[INFO] Model saved to {output_model_path}")