from google_images_download import google_images_download

def download_images(query, limit, output_directory):
    response = google_images_download.googleimagesdownload()
    arguments = {"keywords": query, "limit": limit, "print_urls": True}
    response.download(arguments)

if __name__ == "__main__":
    search_query = "Brad Pitt"
    number_of_images = 100
    directory ='downloads'  # Adjust this based on how many images you want to download
    download_images(search_query, number_of_images, directory)
