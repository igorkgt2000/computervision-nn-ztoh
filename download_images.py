#dette script downloader billeder fra DuckDuckGo baseret på search terms og gemmer dem i en raw folder til senere labeling

import os
import requests
import time
from pathlib import Path
from tqdm import tqdm
from duckduckgo_search import DDGS
from PIL import Image
from io import BytesIO

#download settings
DOWNLOAD_DIR = 'datasets/experimental_dataset/downloaded_raw'  #hvor raw billeder gemmes før labeling
IMAGES_PER_CLASS = 500  #hvor mange billeder du vil downloade per klasse
TIMEOUT = 10  #sekunder før timeout på download
MIN_IMAGE_SIZE = 200  #minimum pixels i width/height for at acceptere billede

#search terms for hver klasse - kan tilføje flere synonymer for bedre variation
SEARCH_TERMS = {
    'hest': ['horse', 'horses grazing', 'wild horse', 'horse portrait', 'brown horse', 'horse running'],
    'lion': ['lion', 'male lion', 'lion pride', 'lion portrait', 'african lion', 'lion roaring'],
    'tiger': ['tiger', 'bengal tiger', 'tiger portrait', 'tiger stripes', 'tiger walking', 'siberian tiger'],
    'zebra': ['zebra', 'zebra stripes', 'zebra herd', 'zebra portrait', 'zebra grazing', 'plains zebra']
}

#download_image downloader et enkelt billede og gemmer det
def download_image(url, save_path, timeout=TIMEOUT):
    try:
        #download billedet
        response = requests.get(url, timeout=timeout, headers={'User-Agent': 'Mozilla/5.0'})
        response.raise_for_status()
        
        #åben som PIL image for at validere det er et rigtigt billede
        img = Image.open(BytesIO(response.content))
        
        #check minimum størrelse
        if img.width < MIN_IMAGE_SIZE or img.height < MIN_IMAGE_SIZE:
            return False
        
        #convert til RGB hvis det er grayscale eller RGBA
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        #gem som JPEG
        img.save(save_path, 'JPEG', quality=95)
        return True
        
    except Exception as e:
        return False

#search_and_download søger efter billeder på DuckDuckGo og downloader dem
def search_and_download(class_name, search_terms, num_images, save_dir):
    
    print(f"\nDownloader billeder for: {class_name}")
    print(f"Search terms: {', '.join(search_terms)}")
    
    #lav folder hvis den ikke findes
    os.makedirs(save_dir, exist_ok=True)
    
    downloaded = 0
    total_found = 0
    
    #søg for hver search term
    for search_term in search_terms:
        
        if downloaded >= num_images:
            break
        
        print(f"  Søger: '{search_term}'...")
        
        try:
            #brug DuckDuckGo til at søge billeder
            with DDGS() as ddgs:
                results = list(ddgs.images(
                    keywords=search_term,
                    max_results=num_images * 2,  #hent flere fordi nogle vil fejle
                    safesearch='moderate'
                ))
                
                total_found += len(results)
                
                #download hvert billede
                for idx, result in enumerate(tqdm(results, desc=f"    Downloading", leave=False)):
                    
                    if downloaded >= num_images:
                        break
                    
                    #lav unikt filnavn
                    filename = f"{class_name}_{search_term.replace(' ', '_')}_{idx:04d}.jpg"
                    save_path = os.path.join(save_dir, filename)
                    
                    #skip hvis allerede downloaded
                    if os.path.exists(save_path):
                        continue
                    
                    #download billedet
                    if download_image(result['image'], save_path):
                        downloaded += 1
                    
                    #lille pause for ikke at spamme serveren
                    time.sleep(0.1)
        
        except Exception as e:
            print(f"    Fejl under søgning for '{search_term}': {e}")
            continue
    
    print(f"  Downloaded: {downloaded}/{num_images} billeder")
    print(f"  Total found: {total_found} (før filtering)")
    
    return downloaded

#main function
def main():
    
    print("=" * 70)
    print("BILLEDE DOWNLOADER FRA DUCKDUCKGO")
    print("=" * 70)
    print(f"\nDownloader {IMAGES_PER_CLASS} billeder per klasse")
    print(f"Gemmer i: {DOWNLOAD_DIR}")
    print(f"Minimum størrelse: {MIN_IMAGE_SIZE}x{MIN_IMAGE_SIZE} pixels")
    
    #lav main download directory
    os.makedirs(DOWNLOAD_DIR, exist_ok=True)
    
    total_downloaded = 0
    
    #download for hver klasse
    for class_name, search_terms in SEARCH_TERMS.items():
        
        save_dir = os.path.join(DOWNLOAD_DIR, class_name)
        
        downloaded = search_and_download(
            class_name=class_name,
            search_terms=search_terms,
            num_images=IMAGES_PER_CLASS,
            save_dir=save_dir
        )
        
        total_downloaded += downloaded
    
    #summary
    print("\n" + "=" * 70)
    print("DOWNLOAD FÆRDIG")
    print("=" * 70)
    print(f"Total billeder downloaded: {total_downloaded}")
    print(f"Fordelt over {len(SEARCH_TERMS)} klasser")
    print(f"\nNæste step:")
    print("1. Kør 'python auto_label.py' for at auto-label med din model")
    print("2. Kør 'python review_and_add.py' for at review og tilføje til træningsdata")
    print("=" * 70)

if __name__ == '__main__':
    main()


