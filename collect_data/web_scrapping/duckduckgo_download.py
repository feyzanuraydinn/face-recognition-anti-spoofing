import os
import time
import requests
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager

def fetch_image_urls(query, max_links_to_fetch, wd, sleep_between_interactions=1):
    def scroll_to_end(wd):
        wd.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(sleep_between_interactions)

    search_url = f"https://duckduckgo.com/?q={query}&iax=images&ia=images"
    wd.get(search_url)
    time.sleep(2)  # Ensure the page loads completely

    image_urls = set()
    image_count = 0
    results_start = 0
    consecutive_scrolls_without_new_images = 0

    while image_count < max_links_to_fetch:
        scroll_to_end(wd)

        thumbnail_results = wd.find_elements(By.CSS_SELECTOR, "img.tile--img__img")
        number_results = len(thumbnail_results)

        if results_start == number_results:
            consecutive_scrolls_without_new_images += 1
        else:
            consecutive_scrolls_without_new_images = 0

        if consecutive_scrolls_without_new_images >= 30:
            print("No more images found.")
            break

        for img in thumbnail_results[results_start:number_results]:
            try:
                src = img.get_attribute('src')
                if src and 'http' in src:
                    image_urls.add(src)
                    image_count = len(image_urls)
                    if len(image_urls) >= max_links_to_fetch:
                        print(f"Found: {len(image_urls)} image links for query '{query}', done!")
                        break
            except Exception as e:
                print(f"Error getting image URL: {e}")
                continue

        results_start = len(thumbnail_results)
        if len(thumbnail_results) == 0:
            print(f"No more thumbnails found for query '{query}'.")
            break

    return list(image_urls)

def save_image(folder_path, url, file_name):
    try:
        response = requests.get(url)
        if response.status_code == 200:
            with open(os.path.join(folder_path, file_name), 'wb') as f:
                f.write(response.content)
            print(f"Saved image {file_name} in {folder_path}")
        else:
            print(f"Failed to retrieve image from {url}")
    except Exception as e:
        print(f"Error occurred while saving image: {e}")

def clear_browser_cache(wd):
    wd.execute_script("window.open('');")
    wd.switch_to.window(wd.window_handles[1])
    wd.get('chrome://settings/clearBrowserData')
    time.sleep(1)
    wd.find_element(By.XPATH, '//settings-ui').send_keys(Keys.ENTER)
    time.sleep(2)
    wd.close()
    wd.switch_to.window(wd.window_handles[0])

def download_images_for_queries(queries, max_links_to_fetch):
    service = Service(ChromeDriverManager().install())
    wd = webdriver.Chrome(service=service)

    for query in queries:
        image_urls = []
        try:
            image_urls = fetch_image_urls(query, max_links_to_fetch, wd)
        finally:
            pass

        folder_path = os.path.join("./duckduckgo_images", query.replace(' ', '_'))
        os.makedirs(folder_path, exist_ok=True)

        for idx, url in enumerate(image_urls):
            save_image(folder_path, url, f"image_{idx + 1}.jpg")
        
        # Clear the browser cache to avoid stale elements
        clear_browser_cache(wd)

    wd.quit()

queries = ["Zoe Kravitz", "Meghan Markle",
           "Patrick J Adams", "Sam Claffin",
           "Rob Mcelhenney", "Ricky Gervais", 
           "Irina Shayk", "Courteney Cox",
           "Jessica Alba", "Zooey Deschanel"]
max_links_to_fetch = 1000 

download_images_for_queries(queries, max_links_to_fetch)
