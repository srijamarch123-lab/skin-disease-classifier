import kaggle
import time

print("Authenticating with Kaggle...")
kaggle.api.authenticate()
print("Authenticated! Starting download...")

while True:
    try:
        kaggle.api.dataset_download_files(
            'kmader/skin-cancer-mnist-ham10000',
            path='.',
            unzip=False,
            quiet=False  
        )
        print("Download complete!")
        break
    except Exception as e:
        print(f"Error: {e}")
        print("Retrying in 5 seconds...")
        time.sleep(5)