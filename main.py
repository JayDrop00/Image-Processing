import os
import base64
import uuid
from datetime import datetime
from flask import Flask, render_template, request, jsonify, redirect, url_for, send_from_directory

from config import UPLOAD_DIR, BASE_DIR
from services import excel_service, face_service, image_search_service

app = Flask(__name__)
app.secret_key = os.urandom(24)


@app.route("/")
def home():
    return render_template("dashboard.html")


@app.route("/login")
def login():
    return render_template("login.html")


@app.route("/register")
def register():
    return render_template("register.html")


@app.route("/search")
def search():
    return render_template("search.html")


@app.route("/scan")
def scan():
    return render_template("scan.html")


@app.route("/api/capture", methods=["POST"])
def api_capture():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"success": False, "error": "No image data"}), 400

    base64_image = data["image"]
    pose_type = data.get("pose_type", "front")
    user_name = data.get("user_name", "user")

    encoding = face_service.encode_face_from_base64(base64_image)
    if encoding is None:
        return jsonify({"success": False, "error": "No face detected in image"}), 400

    if "," in base64_image:
        img_data = base64.b64decode(base64_image.split(",")[1])
    else:
        img_data = base64.b64decode(base64_image)

    filename = f"{user_name}_{pose_type}_{uuid.uuid4().hex[:8]}.jpg"
    filepath = os.path.join(UPLOAD_DIR, filename)
    with open(filepath, "wb") as f:
        f.write(img_data)

    encoding_str = ",".join(str(x) for x in encoding)

    return jsonify({
        "success": True,
        "encoding": encoding_str,
        "photo_path": filepath,
        "filename": filename
    })


@app.route("/api/register", methods=["POST"])
def api_register():
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "error": "No data provided"}), 400

    name = data.get("name", "").strip()
    email = data.get("email", "").strip()
    password = data.get("password", "")
    poses = data.get("poses", [])

    if not name or not email or not password:
        return jsonify({"success": False, "error": "Name, email, and password are required"}), 400

    if len(poses) < 3:
        return jsonify({"success": False, "error": "All 3 face angles are required"}), 400

    if excel_service.email_exists(email):
        return jsonify({"success": False, "error": "Email already registered"}), 400

    poses_data = []
    for pose in poses:
        poses_data.append({
            "pose_type": pose["pose_type"],
            "encoding": pose["encoding"],
            "photo_path": pose.get("photo_path", "")
        })

    user_id = excel_service.add_user(name, email, password, poses_data)

    return jsonify({
        "success": True,
        "user_id": user_id,
        "message": "Registration successful"
    })


@app.route("/api/face_login", methods=["POST"])
def api_face_login():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"success": False, "error": "No image data"}), 400

    base64_image = data["image"]

    encoding = face_service.encode_face_from_base64(base64_image)
    if encoding is None:
        return jsonify({"success": False, "error": "No face detected"}), 400

    users = excel_service.get_all_users()
    if not users:
        return jsonify({"success": False, "error": "No registered users found"}), 404

    match, distance, confidence = face_service.find_match(encoding, users)

    if match:
        return jsonify({
            "success": True,
            "user": {
                "user_id": match["user_id"],
                "name": match["name"],
                "email": match["email"]
            },
            "confidence": confidence,
            "distance": distance
        })
    else:
        return jsonify({
            "success": False,
            "error": "Face not recognized"
        }), 404


@app.route("/api/email_login", methods=["POST"])
def api_email_login():
    data = request.get_json()
    if not data:
        return jsonify({"success": False, "error": "No data provided"}), 400

    email = data.get("email", "").strip()
    password = data.get("password", "")

    if not email or not password:
        return jsonify({"success": False, "error": "Email and password are required"}), 400

    user = excel_service.check_password(email, password)
    if user:
        return jsonify({
            "success": True,
            "user": {
                "user_id": user["user_id"],
                "name": user["name"],
                "email": user["email"]
            }
        })
    else:
        return jsonify({
            "success": False,
            "error": "Invalid email or password"
        }), 401


@app.route("/api/users", methods=["GET"])
def api_users():
    users = excel_service.get_all_users()
    result = []
    for u in users:
        result.append({
            "user_id": u["user_id"],
            "name": u["name"],
            "email": u["email"],
            "num_poses": len(u["poses"])
        })
    return jsonify({"users": result})


@app.route("/datasets/<path:filename>")
def serve_dataset(filename):
    return send_from_directory(os.path.join(BASE_DIR, "static", "datasets"), filename)


@app.route("/api/image_search", methods=["POST"])
def api_image_search():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"success": False, "error": "No image data"}), 400

    base64_image = data["image"]
    encoding = image_search_service.encode_image_from_base64(base64_image)
    if encoding is None:
        return jsonify({"success": False, "error": "Could not process image"}), 400

    stored_vectors = excel_service.get_all_image_vectors()
    if not stored_vectors:
        return jsonify({"success": False, "error": "No images in database. Run extract_vectors.py first."}), 404

    results = image_search_service.find_similar_images(encoding, stored_vectors, top_n=5)

    return jsonify({
        "success": True,
        "results": results,
        "total_compared": len(stored_vectors)
    })


@app.route("/api/analyze_image", methods=["POST"])
def api_analyze_image():
    data = request.get_json()
    if not data or "image" not in data:
        return jsonify({"success": False, "error": "No image data"}), 400

    base64_image = data["image"]
    caption = image_search_service.caption_image(base64_image)

    if caption is None:
        return jsonify({"success": False, "error": "Could not process image"}), 400

    return jsonify({
        "success": True,
        "caption": caption
    })


if __name__ == "__main__":
    excel_service.init_workbook()
    excel_service.init_image_vectors_sheet()
    app.run(debug=True, host="127.0.0.1", port=5000)
