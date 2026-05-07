import cv2
import os
import argparse

def resize_images(input_folder, output_folder, target_size=224):
    subfolders = [f.path for f in os.scandir(input_folder) if f.is_dir()]

    for subfolder in subfolders:
        counter = 0
        dataset_name = os.path.basename(subfolder)
        output_subfolder = os.path.join(output_folder, dataset_name)
        if not os.path.exists(output_subfolder):
            os.makedirs(output_subfolder)

        for filename in os.listdir(subfolder):
            if filename.endswith(('.jpg', '.jpeg', '.png')):
                input_path = os.path.join(subfolder, filename)
                print(f"Processing: {input_path}")

                img = cv2.imread(input_path)
                if img is None:
                    continue

                resized = cv2.resize(img, (target_size, target_size))

                counter += 1
                output_filename = f"{counter}_{filename}"
                output_path = os.path.join(output_subfolder, output_filename)
                cv2.imwrite(output_path, resized)

    print("Resizing completed.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Resize images to target size")
    parser.add_argument("--input", required=True, help="Input folder path")
    parser.add_argument("--output", required=True, help="Output folder path")
    parser.add_argument("--size", type=int, default=224, help="Target size (default: 224)")
    args = parser.parse_args()

    resize_images(args.input, args.output, args.size)
