import shutil
import os
import time

def clean():
    if os.path.exists("dataset"):
        print("Removing 'dataset' directory...")
        try:
            shutil.rmtree("dataset")
            print("Successfully removed.")
        except Exception as e:
            print(f"Error removing: {e}")
            # Retry once
            time.sleep(1)
            try:
                shutil.rmtree("dataset")
                print("Retry successful.")
            except Exception as e2:
                print(f"Retry failed: {e2}")

if __name__ == "__main__":
    clean()
