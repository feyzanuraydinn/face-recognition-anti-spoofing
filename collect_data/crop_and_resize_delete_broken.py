import cv2
import os
import argparse

def crop_and_resize_faces(input_folder, output_folder):
    """Crop and resize faces, delete broken images."""
    cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade_path)

    subfolders = [f.path for f in os.scandir(input_folder) if f.is_dir()]

    for subfolder in subfolders:
        dataset_name = os.path.basename(subfolder)
        output_subfolder = os.path.join(output_folder, dataset_name)
        if not os.path.exists(output_subfolder):
            os.makedirs(output_subfolder)

        for filename in os.listdir(subfolder):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                input_path = os.path.join(subfolder, filename)
                print(f"Processing: {input_path}")

                img = cv2.imread(input_path)
                if img is None:
                    print(f"Error: Could not load image, deleting: {input_path}")
                    os.remove(input_path)
                    continue

                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

                for i, (x, y, w, h) in enumerate(faces):
                    face_img = img[y:y+h, x:x+w]
                    face_img_resized = cv2.resize(face_img, (224, 224))

                    output_filename = f"{i+1}_{filename}"
                    output_path = os.path.join(output_subfolder, output_filename)
                    cv2.imwrite(output_path, face_img_resized)

    print("Face detection, cropping and resizing completed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Crop and resize faces, delete broken images")
    parser.add_argument("--input", required=True, help="Input folder path")
    parser.add_argument("--output", required=True, help="Output folder path")
    args = parser.parse_args()

    crop_and_resize_faces(args.input, args.output)
