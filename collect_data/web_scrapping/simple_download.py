from simple_image_download import simple_image_download as simp
import argparse

def download_images(names, limit=300):
    response = simp.simple_image_download
    for name in names:
        response().download(name, limit)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download images using simple_image_download")
    parser.add_argument("--names", nargs='+', required=True, help="List of names to search")
    parser.add_argument("--limit", type=int, default=300, help="Number of images per name")
    args = parser.parse_args()

    download_images(args.names, args.limit)