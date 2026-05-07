from bing_image_downloader import downloader
import argparse
import os

def download_from_list(names, limit=100, output_dir='bing_images'):
    for name in names:
        downloader.download(name, limit=limit, output_dir=output_dir,
                          adult_filter_off=True, force_replace=False, timeout=60)

def load_names_from_file(file_path):
    names = []
    with open(file_path, 'r') as file:
        for line in file:
            if ': ' in line:
                _, name = line.strip().split(': ')
                names.append(name)
            else:
                names.append(line.strip())
    return names

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download images from Bing")
    parser.add_argument("--names", nargs='+', help="List of names to search")
    parser.add_argument("--file", help="Path to file containing names")
    parser.add_argument("--limit", type=int, default=100, help="Number of images per name")
    parser.add_argument("--output", default="bing_images", help="Output directory")
    args = parser.parse_args()

    if args.file:
        names = load_names_from_file(args.file)
    elif args.names:
        names = args.names
    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(os.path.dirname(script_dir))
        default_file = os.path.join(project_root, 'files', 'classes.txt')
        if os.path.exists(default_file):
            names = load_names_from_file(default_file)
        else:
            print("Please provide --names or --file argument")
            exit(1)

    download_from_list(names, args.limit, args.output)