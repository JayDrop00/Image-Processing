import os
import hashlib
from datetime import datetime
from openpyxl import Workbook, load_workbook
from config import USERS_EXCEL


def _hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()


def init_workbook():
    if not os.path.exists(USERS_EXCEL):
        wb = Workbook()
        ws = wb.active
        ws.title = "Users"
        headers = [
            "user_id", "name", "email", "password_hash",
            "pose_type", "face_encoding", "photo_path", "created_at"
        ]
        ws.append(headers)
        wb.save(USERS_EXCEL)
        return wb
    return load_workbook(USERS_EXCEL)


def _get_next_user_id(ws):
    max_id = 0
    for row in ws.iter_rows(min_row=2, max_col=1, values_only=True):
        if row[0] is not None:
            try:
                val = int(row[0])
                if val > max_id:
                    max_id = val
            except (ValueError, TypeError):
                pass
    return max_id + 1


def add_user(name, email, password, poses):
    wb = init_workbook()
    ws = wb.active

    user_id = _get_next_user_id(ws)
    password_hash = _hash_password(password)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    for pose in poses:
        pose_type = pose["pose_type"]
        encoding_str = pose["encoding"]
        photo_path = pose.get("photo_path", "")

        ws.append([
            user_id, name, email, password_hash,
            pose_type, encoding_str, photo_path, now
        ])

    wb.save(USERS_EXCEL)
    return user_id


def get_all_users():
    wb = init_workbook()
    ws = wb.active
    users = {}

    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        user_id = int(row[0])
        if user_id not in users:
            users[user_id] = {
                "user_id": user_id,
                "name": row[1],
                "email": row[2],
                "password_hash": row[3],
                "poses": []
            }
        users[user_id]["poses"].append({
            "pose_type": row[4],
            "face_encoding": row[5],
            "photo_path": row[6]
        })

    return list(users.values())


def get_user_by_email(email):
    wb = init_workbook()
    ws = wb.active

    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[2] == email:
            return {
                "user_id": int(row[0]),
                "name": row[1],
                "email": row[2],
                "password_hash": row[3]
            }
    return None


def check_password(email, password):
    user = get_user_by_email(email)
    if user is None:
        return None
    if user["password_hash"] == _hash_password(password):
        return user
    return None


def email_exists(email):
    return get_user_by_email(email) is not None


def init_image_vectors_sheet():
    wb = load_workbook(USERS_EXCEL)
    if "image_vectors" in wb.sheetnames:
        return wb
    ws = wb.create_sheet("image_vectors")
    headers = ["image_id", "image_name", "image_path", "vector", "created_at"]
    ws.append(headers)
    wb.save(USERS_EXCEL)
    return wb


def _get_next_image_id(ws):
    max_id = 0
    for row in ws.iter_rows(min_row=2, max_col=1, values_only=True):
        if row[0] is not None:
            try:
                val = int(row[0])
                if val > max_id:
                    max_id = val
            except (ValueError, TypeError):
                pass
    return max_id + 1


def add_image_vector(image_name, image_path, vector):
    wb = load_workbook(USERS_EXCEL)
    if "image_vectors" not in wb.sheetnames:
        init_image_vectors_sheet()
        wb = load_workbook(USERS_EXCEL)
    ws = wb["image_vectors"]

    image_id = _get_next_image_id(ws)
    vector_str = ",".join(str(x) for x in vector)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    ws.append([image_id, image_name, image_path, vector_str, now])
    wb.save(USERS_EXCEL)
    return image_id


def get_all_image_vectors():
    wb = load_workbook(USERS_EXCEL)
    if "image_vectors" not in wb.sheetnames:
        return []
    ws = wb["image_vectors"]
    vectors = []
    for row in ws.iter_rows(min_row=2, values_only=True):
        if row[0] is None:
            continue
        try:
            vector = [float(x) for x in row[3].split(",")]
        except (ValueError, TypeError, AttributeError):
            continue
        vectors.append({
            "image_id": int(row[0]),
            "image_name": row[1],
            "image_path": row[2],
            "vector": vector
        })
    return vectors


def get_image_vectors_count():
    wb = load_workbook(USERS_EXCEL)
    if "image_vectors" not in wb.sheetnames:
        return 0
    ws = wb["image_vectors"]
    count = 0
    for row in ws.iter_rows(min_row=2, max_col=1, values_only=True):
        if row[0] is not None:
            count += 1
    return count
