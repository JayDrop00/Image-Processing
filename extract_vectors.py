import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # ← moved up

from services.image_search_service import encode_image_from_path  # ← now works
from config import BASE_DIR, USERS_EXCEL
from openpyxl import load_workbook

DATASET_DIR = os.path.join(BASE_DIR, "static", "datasets")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}
BATCH_SIZE = 50

def encode_image(image_path):
    return encode_image_from_path(image_path)

def get_existing_names(ws):
    existing = set()
    for row in ws.iter_rows(min_row=2, max_col=2, values_only=True):
        if row[1]:
            existing.add(row[1])
    return existing


def main():
    print("=== Image Vector Extraction (Optimized) ===")
    print(f"Dataset directory: {DATASET_DIR}")

    if not os.path.exists(DATASET_DIR):
        print(f"ERROR: Dataset directory not found: {DATASET_DIR}")
        return

    image_files = sorted([
        f for f in os.listdir(DATASET_DIR)
        if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
    ])
    total = len(image_files)
    print(f"Found {total} images")

    if total == 0:
        print("No images found. Exiting.")
        return

    wb = load_workbook(USERS_EXCEL)
    if "image_vectors" not in wb.sheetnames:
        ws = wb.create_sheet("image_vectors")
        ws.append(["image_id", "image_name", "image_path", "vector", "created_at"])
    else:
        ws = wb["image_vectors"]

    existing_names = get_existing_names(ws)
    print(f"Already extracted: {len(existing_names)} images, skipping them")

    next_id = 1
    for row in ws.iter_rows(min_row=2, max_col=1, values_only=True):
        if row[0] is not None:
            try:
                val = int(row[0])
                if val >= next_id:
                    next_id = val + 1
            except (ValueError, TypeError):
                pass

    to_process = [f for f in image_files if f not in existing_names]
    print(f"To process: {len(to_process)} images")

    if not to_process:
        print("Nothing to do. All images already extracted.")
        return

    success_count = 0
    fail_count = 0
    batch_rows = []
    start_time = time.time()
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for i, filename in enumerate(to_process, 1):
        image_path = os.path.join(DATASET_DIR, filename)

        try:
            encoding = encode_image(image_path)
            if encoding is None:
                fail_count += 1
                continue

            vector_str = ",".join(str(x) for x in encoding)
            batch_rows.append([next_id, filename, image_path, vector_str, now])
            next_id += 1
            success_count += 1
        except Exception as e:
            fail_count += 1
            continue

        if len(batch_rows) >= BATCH_SIZE:
            for row in batch_rows:
                ws.append(row)
            batch_rows = []

        if i % 100 == 0:
            elapsed = time.time() - start_time
            rate = i / elapsed if elapsed > 0 else 0
            eta = (len(to_process) - i) / rate if rate > 0 else 0
            print(
                f"  [{i}/{len(to_process)}] | "
                f"ok={success_count} fail={fail_count} | "
                f"{rate:.1f} img/s | ETA: {eta/60:.1f}min"
            )

    if batch_rows:
        for row in batch_rows:
            ws.append(row)

    wb.save(USERS_EXCEL)

    elapsed = time.time() - start_time
    print(f"\n=== Done ===")
    print(f"Processed: {success_count + fail_count} | Success: {success_count} | Failed: {fail_count}")
    print(f"Total in DB: {success_count + len(existing_names)}")
    print(f"Time: {elapsed/60:.1f} minutes")


if __name__ == "__main__":
    main()
