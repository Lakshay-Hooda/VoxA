import os
import json
import subprocess
import concurrent.futures

# Paths
JSON_PATH = "Datasets(MS-ASL)/MSASL_train.json"
OUTPUT_DIR = "asl_dataset"
NUM_CLASSES = 100

# 🚀 TURBO SETTING: How many videos to download at the exact same time
MAX_THREADS = 5  # You can bump this to 8 or 10 if your Wi-Fi is incredibly fast

os.makedirs(OUTPUT_DIR, exist_ok=True)

def download_and_trim(url, start_time, end_time, output_filename, gloss):
    target_path = os.path.join(OUTPUT_DIR, output_filename)
    
    if os.path.exists(target_path):
        return True

    try:
        get_url_cmd = f'python -m yt_dlp -g "{url}" -f "bestvideo[ext=mp4]/mp4" --quiet'
        stream_url = subprocess.check_output(get_url_cmd, shell=True, text=True).strip()
    except Exception:
        # Silently fail for dead links to keep the terminal clean during multithreading
        return False

    cmd = f'ffmpeg -ss {start_time} -to {end_time} -i "{stream_url}" -c:v libx264 -c:a aac "{target_path}" -y'
    
    try:
        result = subprocess.run(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        if result.returncode == 0:
            print(f"✅ Downloaded: {gloss} ({output_filename})")
            return True
        return False
    except Exception:
        return False

def main():
    if not os.path.exists(JSON_PATH):
        print(f"Error: Cannot find the metadata file at '{JSON_PATH}'.")
        return

    with open(JSON_PATH, "r") as f:
        data = json.load(f)

    # Gather all tasks first
    tasks = []
    for idx, entry in enumerate(data):
        if entry['label'] < NUM_CLASSES:
            label = entry['label']
            gloss = entry['text'].replace(" ", "_").lower()
            filename = f"label{label}_{gloss}_{idx}.mp4"
            tasks.append((entry['url'], entry['start_time'], entry['end_time'], filename, gloss))

    print(f"🚀 TURBO MODE ACTIVATED: Downloading {MAX_THREADS} videos concurrently...")
    success_count = 0
    
    # Launch the multi-threaded swarm
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_THREADS) as executor:
        # Submit all tasks to the thread pool
        futures = {executor.submit(download_and_trim, t[0], t[1], t[2], t[3], t[4]): t for t in tasks}
        
        # As each thread finishes a video, count it
        for future in concurrent.futures.as_completed(futures):
            if future.result():
                success_count += 1

    print(f"\nPipeline finished! Successfully downloaded {success_count} clips.")

if __name__ == "__main__":
    main()