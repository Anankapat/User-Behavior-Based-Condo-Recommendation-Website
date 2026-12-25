
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
import mysql.connector
import json
import math
import os
import uuid
import re
import numpy as np
import pandas as pd
import tensorflow as tf
import tensorflow_recommenders as tfrs
layers = tf.keras.layers
import traceback
from flask_mail import Mail, Message
import secrets
import hashlib
from decimal import Decimal
from datetime import datetime, date , timedelta
from werkzeug.utils import secure_filename
import shutil

app = Flask(__name__)
app.secret_key = "your_secret_key"  # เปลี่ยนเป็นของคุณเอง
mail = Mail()

# ====== MAIL CONFIG (Gmail SMTP) ======
app.config["MAIL_SERVER"] = "smtp.gmail.com"
app.config["MAIL_PORT"] = 587
app.config["MAIL_USE_TLS"] = True
app.config["MAIL_USE_SSL"] = False
app.config["MAIL_USERNAME"] = "mail"  # ✅ เปลี่ยนเป็น gmail ผู้ส่ง
app.config["MAIL_PASSWORD"] = "password"  # ✅ App Password 16 ตัว
app.config["MAIL_DEFAULT_SENDER"] = ("Condo Recommender", app.config["MAIL_USERNAME"])

mail.init_app(app)

#เเปลง token
def sha256(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

#กำหนดหน้าโหลด
PER_LOAD = 12

#กำหนดเเนะนำ
MODEL_TOP_PROJECTS = 12
MODEL_TOP_LISTINGS = 12

#กำหนด top k ผู้ใช้คล้ายกัน
SIMILAR_TOP_K = 5

#กำหนดค่าเวลาใน verify
VERIFY_EXPIRE_MINUTES = 5


db_config = {
    "host": "localhost",
    "user": "myuser",
    "password": "mypassword",
    "database": "condo_db"
}

def get_db_connection():
    return mysql.connector.connect(**db_config)

# =======================
# Upload config

# =======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_ROOT = os.path.join(BASE_DIR, "static", "uploads")
LISTING_IMAGES_DIR = os.path.join(UPLOAD_ROOT, "listing_images")
LISTING_DOCS_DIR = os.path.join(UPLOAD_ROOT, "listing_docs")

PROJECT_REQUESTS_DIR = os.path.join(UPLOAD_ROOT, "project_requests")
PROJECT_REQUEST_DOCS_DIR = os.path.join(UPLOAD_ROOT, "project_request_docs")
PROJECTS_DIR = os.path.join(UPLOAD_ROOT, "projects")

ALLOWED_IMAGE_EXT = {"jpg", "jpeg", "png", "webp"}
ALLOWED_DOC_EXT = {"pdf", "jpg", "jpeg", "png"}
app.config["MAX_CONTENT_LENGTH"] = 30 * 1024 * 1024  # 30MB

def ensure_upload_dirs():
    os.makedirs(LISTING_IMAGES_DIR, exist_ok=True)
    os.makedirs(LISTING_DOCS_DIR, exist_ok=True)
    os.makedirs(PROJECT_REQUESTS_DIR, exist_ok=True)
    os.makedirs(PROJECT_REQUEST_DOCS_DIR, exist_ok=True)
    os.makedirs(PROJECTS_DIR, exist_ok=True)

def allowed_file(filename, allowed_ext_set):
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in allowed_ext_set

def save_file_uuid(file_storage, target_dir, allowed_ext_set, prefix="file"):
    """
    เซฟไฟล์ด้วยชื่อ UUID
    ✅ คืนค่า path สำหรับเก็บ DB แบบเริ่มที่ uploads/...
       เช่น uploads/listing_images/xxx.jpg
    """
    if not file_storage or not file_storage.filename:
        return None

    filename = secure_filename(file_storage.filename)
    if not allowed_file(filename, allowed_ext_set):
        return None

    ext = filename.rsplit(".", 1)[1].lower()
    new_name = f"{prefix}_{uuid.uuid4().hex}.{ext}"

    full_path = os.path.join(target_dir, new_name)
    file_storage.save(full_path)

    static_root = os.path.join(BASE_DIR, "static")
    rel = os.path.relpath(full_path, static_root).replace("\\", "/")
    # rel => uploads/listing_images/xxx.jpg หรือ uploads/listing_docs/xxx.pdf
    return rel

def save_files_uuid(file_list, target_dir, allowed_ext_set, prefix="file"):
    paths = []
    for f in file_list or []:
        p = save_file_uuid(f, target_dir, allowed_ext_set, prefix=prefix)
        if p:
            paths.append(p)
    return paths

def copy_project_request_image_to_projects(rel_path):
    """
    รับ path เช่น uploads/project_requests/xxx.jpg
    แล้วคัดลอกไปเป็น uploads/projects/ชื่อใหม่.jpg
    คืนค่า path ใหม่สำหรับเก็บใน tb_projects.cover_image_path
    """
    if not rel_path:
        return None

    rel_path = str(rel_path).strip().replace("\\", "/")
    if not rel_path:
        return None

    src_abs = os.path.join(BASE_DIR, "static", rel_path)
    if not os.path.isfile(src_abs):
        return rel_path

    ext = os.path.splitext(src_abs)[1].lower() or ".jpg"
    new_name = f"project_{uuid.uuid4().hex}{ext}"
    dst_abs = os.path.join(PROJECTS_DIR, new_name)

    shutil.copy2(src_abs, dst_abs)
    return f"uploads/projects/{new_name}"

# =======================
# Recommend Helpers 
# =======================
def to_list(v):
    """รับค่า 'a,b,c' หรือ None แล้วคืน list"""
    if v is None:
        return []
    if isinstance(v, float) and pd.isna(v):
        return []
    s = str(v).strip()
    if not s or s.lower() == "nan":
        return []
    return [x.strip() for x in s.split(",") if x.strip()]

def split_csv(x):
    return to_list(x)

def build_vocab(series_of_lists: pd.Series):
    """series ที่แต่ละแถวเป็น list -> สร้าง vocab"""
    vocab = set()
    for xs in series_of_lists.tolist():
        if xs is None or (isinstance(xs, float) and pd.isna(xs)):
            xs = []
        if not isinstance(xs, list):
            xs = to_list(xs)
        for v in (xs or []):
            if v is None:
                continue
            t = str(v).strip()
            if t:
                vocab.add(t)
    return sorted(vocab)

def add_multi_hot(df, col, vocab):
    """สร้างคอลัมน์ 0/1 ต่อคำใน vocab"""
    for v in vocab:
        df[v] = df[col].apply(lambda xs: 1 if v in (xs or []) else 0)
    return df

def make_id_map(values):
    uniq = list(pd.unique(values))
    to_idx = {v: i for i, v in enumerate(uniq)}
    return to_idx, uniq

def distance_to_score(dist_km, max_km=30.0, scale=7.0):
    """
    ใกล้ = คะแนนสูง
    dist=0 => scale
    dist>=max_km => 0
    """
    if dist_km is None:
        return 0.0
    try:
        d = float(dist_km)
    except:
        return 0.0
    if d < 0:
        d = 0.0
    d = min(d, max_km)
    return float(scale * (1.0 - (d / max_km)))

def print_score_tables(user_id, top_df: pd.DataFrame):
    """พิมพ์ตารางคะแนนใน terminal """
    try:
        pd.set_option("display.max_rows", 200)
        pd.set_option("display.max_columns", 200)
        pd.set_option("display.width", 200)
    except:
        pass

    print("\n" + "="*70)
    print(f"Recommended Projects for User : {user_id}")
    print("="*70)

    if top_df.empty:
        print("(no results)")
        return

    # ตารางรวม
    cols = ["project_id","project_name","final_score","predicted_score","similarity_score","distance_score"]
    cols = [c for c in cols if c in top_df.columns]
    print(top_df[cols].to_string(index=False))

    # ตารางแยก
    if "predicted_score" in top_df.columns:
        print("\n[ predicted_score ]")
        print(
            top_df[["project_name", "predicted_score"]]
            .sort_values("predicted_score", ascending=False)
            .to_string(index=False)
        )

    if "similarity_score" in top_df.columns:
        print("\n[ similarity_score ]")
        print(
            top_df[["project_name", "similarity_score"]]
            .sort_values("similarity_score", ascending=False)
            .to_string(index=False)
        )

    if "distance_score" in top_df.columns:
        print("\n[ distance_score ]")
        show_cols = ["project_name", "distance_km", "distance_score"]
        show_cols = [c for c in show_cols if c in top_df.columns]
        print(
            top_df[show_cols]
            .sort_values("distance_score", ascending=False)
            .to_string(index=False)
        )

# -----------------------
# Helpers
# -----------------------
def normalize_value(v):
    if isinstance(v, Decimal):
        return float(v)
    if isinstance(v, datetime):
        return v.isoformat(sep=" ", timespec="seconds")
    if isinstance(v, date):
        return v.isoformat()
    return v

def normalize_rows(rows):
    out = []
    for r in rows or []:
        out.append({k: normalize_value(v) for k, v in r.items()})
    return out

def haversine_km(lat1, lng1, lat2, lng2):
    R = 6371.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lng2 - lng1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def admin_required():
    # ✅ แยกให้ไปหน้า admin login
    if "user_id" not in session:
        flash("กรุณาเข้าสู่ระบบแอดมินก่อน", "danger")
        return redirect(url_for("admin_login"))
    if session.get("role") != "admin":
        flash("หน้านี้สำหรับแอดมินเท่านั้น", "danger")
        return redirect(url_for("home"))
    return True

def fix_path(path):
    """
    แปลง path ที่เก็บใน DB ให้เป็น URL ใช้งานได้จริงบนเว็บ
    รองรับ:
      - uploads/...
      - /uploads/...
      - static/...
      - /static/...
      - http(s)://...
      - path ที่มี backslash จาก Windows
    """
    if not path:
        return None

    s = str(path).strip().replace("\\", "/")
    if not s:
        return None

    if s.startswith("http://") or s.startswith("https://"):
        return s

    if s.startswith("/static/"):
        return s

    if s.startswith("static/"):
        return "/" + s

    if s.startswith("uploads/"):
        return "/static/" + s

    if s.startswith("/uploads/"):
        return "/static" + s
    
    return "/static/" + s.lstrip("/")


# ไว้ตรวจ login
def login_required():
    if "user_id" not in session:
        flash("กรุณาเข้าสู่ระบบก่อน", "danger")
        return redirect(url_for("login"))
    return True



# ไว้เเปลงค่า Ulr เป็น Sqlwhere params ไว้ให้ส่วนอื่นนำไปใช้งาน
# ex filters_obj ไว้ให้เว็บจำค่าฟิลที่เปลี่ยน เผื่อไว้ตอนรีเฟรชหน้า
def build_project_filters(): 
    name = request.args.get("name", "").strip()
    district = request.args.get("district", "").strip()
    nearby = request.args.get("nearby", "").strip()
    room_types_raw = request.args.get("room_types", "").strip()
    room_types = [x.strip() for x in room_types_raw.split(",") if x.strip()] if room_types_raw else [] 
    where = []
    params = []
    if name:
        where.append("p.name LIKE %s")
        params.append(f"%{name}%")

    if district:
        where.append("p.district = %s")
        params.append(district)

    if nearby:
        where.append("p.location LIKE %s")
        params.append(f"%{nearby}%")

    if room_types:
        likes = []
        for rt in room_types:
            likes.append("p.room_type LIKE %s")
            params.append(f"%{rt}%")
        where.append("(" + " OR ".join(likes) + ")")

    sql_where = ("WHERE " + " AND ".join(where)) if where else ""
    filters_obj = {"name": name, "district": district, "nearby": nearby, "room_types": room_types}
    return sql_where, params, filters_obj


# ฟังชันสำหรับ verifyy
def send_verify_email(email: str, token: str):
    verify_link = url_for("verify_email", token=token, _external=True)

    msg = Message(
        subject="ยืนยันอีเมลสมัครสมาชิก",
        recipients=[email],
    )

    msg.body = f"""ยืนยันอีเมลสมัครสมาชิก

กดลิงก์นี้เพื่อยืนยันอีเมล (หมดอายุ {VERIFY_EXPIRE_MINUTES} นาที):
{verify_link}

หากคุณไม่ได้สมัคร สามารถละเว้นอีเมลนี้ได้
"""

    msg.html = render_template(
        "email/verify_email.html",
        verify_link=verify_link,
        minutes=VERIFY_EXPIRE_MINUTES,
        year=datetime.now().year
    )

    mail.send(msg)



# ฟังชันสำหรับลบ account ที่หมดเวลาแล้วยังไม่ verify
def cleanup_expired_unverified_users(conn=None):
    own_conn = False
    if conn is None:
        conn = get_db_connection()
        own_conn = True

    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("""
            SELECT DISTINCT v.user_id
            FROM tb_email_verifications v
            JOIN tb_users u ON u.user_id = v.user_id
            WHERE u.email_verified = 0
              AND v.used_at IS NULL
              AND v.expires_at < %s
        """, (datetime.now(),))
        rows = cur.fetchall() or []
        cur.close()

        user_ids = [int(r["user_id"]) for r in rows if r.get("user_id") is not None]
        if not user_ids:
            return 0

        ph = ",".join(["%s"] * len(user_ids))

        cur2 = conn.cursor()

        # ลบ token ก่อน
        cur2.execute(
            f"DELETE FROM tb_email_verifications WHERE user_id IN ({ph})",
            tuple(user_ids)
        )

        # ลบเฉพาะ user ที่ยังไม่ verify
        cur2.execute(
            f"DELETE FROM tb_users WHERE email_verified = 0 AND user_id IN ({ph})",
            tuple(user_ids)
        )

        deleted = cur2.rowcount
        conn.commit()
        cur2.close()
        return deleted

    except Exception:
        conn.rollback()
        raise
    finally:
        if own_conn:
            conn.close()



# หน้า Index มีรับ filter ละนำมาหาprojecct 12 อัน
@app.route("/", methods=["GET"])
def index():
    if "user_id" in session:
        return redirect(url_for("home"))  
    sql_where, params, filters_obj = build_project_filters()
    conn = get_db_connection() 
    cursor = conn.cursor(dictionary=True)
    cursor.execute(f"""
        SELECT p.project_id, p.name, p.district, p.location, p.common_sqm, p.room_type, p.cover_image_path
        FROM tb_projects p
        {sql_where}
        ORDER BY p.project_id DESC
        LIMIT 12
    """, tuple(params))

    projects = cursor.fetchall()
    cursor.close()
    conn.close()
    projects = normalize_rows(projects)

    projects_json = json.dumps(projects, ensure_ascii=False)
    filters_json = json.dumps(filters_obj, ensure_ascii=False)  

    return render_template("index.html", projects_json=projects_json, filters_json=filters_json)




# ============================================================
# ✅ Public APIs (สำหรับ index.html)
# ============================================================
# โหลดรายการโครงการแบบแบ่งหน้า
@app.route("/api/public/projects")
def api_public_projects():
    limit = int(request.args.get("limit", PER_LOAD)) 
    offset = int(request.args.get("offset", 0))

    sql_where, params, _ = build_project_filters() 
    # เอา filter จาก URL ไปสร้าง WHERE

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(f"""
        SELECT p.project_id, p.name, p.district, p.location, p.common_sqm, p.room_type, p.cover_image_path
        FROM tb_projects p
        {sql_where}
        ORDER BY p.project_id DESC
        LIMIT %s OFFSET %s
    """, tuple(params + [limit, offset]))
    rows = cursor.fetchall()
    cursor.close()
    conn.close()
    return jsonify({"projects": normalize_rows(rows)})





# ไว้เช็ค Total สำหรับปุ่มดูเพิ่มเติม
@app.route("/api/public/projects/meta")
def api_public_projects_meta():
    sql_where, params, _ = build_project_filters()

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(f"SELECT COUNT(*) FROM tb_projects p {sql_where}", tuple(params))
    total = cursor.fetchone()[0]
    cursor.close()
    conn.close()
    return jsonify({"total": total})






# ไว้ทำdropdown
@app.route("/api/public/filters/options")
def api_public_filters_options():
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
        SELECT DISTINCT district
        FROM tb_projects
        WHERE district IS NOT NULL AND district <> ''
        ORDER BY district
    """)
    districts = [r[0] for r in cursor.fetchall()]

    cursor.execute("SELECT room_type FROM tb_projects WHERE room_type IS NOT NULL AND room_type <> ''")
    rt_rows = cursor.fetchall()
    rt_set = set()
    for (rt,) in rt_rows:
        for x in str(rt).split(","):
            t = x.strip()
            if t:
                rt_set.add(t)
    room_types = sorted(list(rt_set))

    cursor.execute("SELECT location FROM tb_projects WHERE location IS NOT NULL AND location <> ''")
    loc_rows = cursor.fetchall()
    near_set = set()
    for (loc,) in loc_rows:
        for x in str(loc).split(","):
            t = x.strip()
            if t:
                near_set.add(t)
    nearbys = sorted(list(near_set))

    cursor.close()
    conn.close()
    return jsonify({"districts": districts, "room_types": room_types, "nearbys": nearbys})





# ทำงานกับช่อง search
@app.route("/api/public/projects/suggest")
def api_public_projects_suggest():
    term = request.args.get("term", "").strip()
    if not term:
        return jsonify({"suggestions": []})

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT name
        FROM tb_projects
        WHERE name LIKE %s
        ORDER BY name
        LIMIT 10
    """, (f"{term}%",))
    suggestions = [r[0] for r in cursor.fetchall()]
    cursor.close()
    conn.close()

    return jsonify({"suggestions": suggestions})






# ส่วนเช็คตอน login
@app.route("/login", methods=["GET", "POST"])
def login():
    cleanup_expired_unverified_users()

    if request.method == "POST":
        login_input = request.form.get("login", "").strip()
        password = request.form.get("password", "").strip()

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT * FROM tb_users WHERE email=%s OR username=%s LIMIT 1",
            (login_input, login_input)
        )
        user = cursor.fetchone()
        cursor.close()
        conn.close()

        # ถ้าเจอ user และรหัสผ่านตรงกัน → ถือว่า login ผ่าน
        # เก็บข้อมูลลง session เพื่อให้หน้าอื่นรู้ว่า “ล็อกอินอยู่”
        if user and user.get("password") == password:

            if int(user.get("email_verified", 0)) != 1:
                flash("กรุณายืนยันอีเมลก่อนเข้าสู่ระบบ (ตรวจสอบอีเมลของคุณ)", "danger")
                return redirect(url_for("login"))

            session["user_id"] = user["user_id"]
            session["role"] = user.get("role", "user")
            session["user_name"] = user.get("username", "")

            flash("เข้าสู่ระบบสำเร็จ", "success")
            return redirect(url_for("home"))

        flash("อีเมลหรือรหัสผ่านไม่ถูกต้อง", "danger")
        return redirect(url_for("login"))

    return render_template("login.html")



# ส่วน logout
@app.route("/logout")
def logout():
    session.clear()
    flash("ออกจากระบบเรียบร้อยแล้ว", "success")
    return redirect(url_for("login"))



# ส่วนสมัครสมาชิก register
@app.route("/register", methods=["GET", "POST"])
def register():
    cleanup_expired_unverified_users()

    if request.method == "POST":
        username = (request.form.get("username", "") or "").strip()
        email = (request.form.get("email", "") or "").strip().lower()
        password = (request.form.get("password", "") or "").strip()
        confirm_password = (request.form.get("confirm_password", "") or "").strip()

        gender = (request.form.get("gender", "") or "").strip()
        birthday = (request.form.get("birthday", "") or "").strip()
        occupation = (request.form.get("occupation", "") or "").strip()
        income = (request.form.get("income", "") or "").strip()

        prefer_mode = (request.form.get("prefer_mode", "") or "").strip()
        bedroom_prefer = ",".join(request.form.getlist("bedroom_prefer"))
        prefer_nearby = ",".join(request.form.getlist("prefer_nearby"))

        home_lat = (request.form.get("home_lat", "") or "").strip()
        home_lng = (request.form.get("home_lng", "") or "").strip()

        # แปลง gender
        if gender == "ชาย":
            gender = "M"
        elif gender == "หญิง":
            gender = "F"
        else:
            gender = None

        form = {
            "username": username,
            "email": email,
            "gender": gender,
            "birthday": birthday,
            "occupation": occupation,
            "income": income,
            "prefer_mode": prefer_mode,
            "bedroom_prefer": request.form.getlist("bedroom_prefer"),
            "prefer_nearby": request.form.getlist("prefer_nearby"),
            "home_lat": home_lat,
            "home_lng": home_lng,
        }
        errors = {}

        # validate
        if not username:
            errors["username"] = "กรุณากรอกชื่อผู้ใช้"
        if not email:
            errors["email"] = "กรุณากรอกอีเมล"
        if not password or not confirm_password:
            errors["password"] = "กรุณากรอกรหัสผ่านและยืนยันรหัสผ่าน"
        if password != confirm_password:
            errors["confirm_password"] = "รหัสผ่านและยืนยันรหัสผ่านไม่ตรงกัน"
        if password and len(password) < 8:
            errors["password"] = "รหัสผ่านต้องมีความยาวอย่างน้อย 8 ตัวอักษร"
        if not home_lat or not home_lng:
            errors["home"] = "กรุณาเลือกตำแหน่งจากแผนที่"
        if not email:
            errors["email"] = "กรุณากรอกอีเมล"
        elif not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email, re.IGNORECASE):
            errors["email"] = "กรุณากรอกอีเมลให้ถูกต้อง เช่น example@gmail.com"
            
        # ✅ เช็ควันเกิด / อายุ
        if not birthday:
            errors["birthday"] = "กรุณาเลือกวันเกิด"
        else:
            try:
                b = datetime.strptime(birthday, "%Y-%m-%d").date()
                today = date.today()

                age = today.year - b.year
                if (today.month, today.day) < (b.month, b.day):
                    age -= 1

                if age < 18:
                    errors["birthday"] = "อายุต้องไม่น้อยกว่า 18 ปี"
            except ValueError:
                errors["birthday"] = "รูปแบบวันเกิดไม่ถูกต้อง"

        # แปลง lat/lng
        try:
            home_lat_value = float(home_lat) if home_lat else None
            home_lng_value = float(home_lng) if home_lng else None
        except ValueError:
            errors["home"] = "พิกัดบ้านไม่ถูกต้อง กรุณาเลือกจากแผนที่"

        if errors:
            return render_template("register.html", errors=errors, form=form), 400

        birthday_value = birthday if birthday else None
        occupation_value = occupation if occupation else None
        income_value = income if income else None
        prefer_mode_value = prefer_mode if prefer_mode else None
        bedroom_prefer_value = bedroom_prefer if bedroom_prefer else None
        prefer_nearby_value = prefer_nearby if prefer_nearby else None

        conn = get_db_connection()
        try:
            cleanup_expired_unverified_users(conn)

            cur = conn.cursor(dictionary=True)

            # เช็ค username ซ้ำ
            cur.execute("SELECT user_id, email_verified FROM tb_users WHERE username=%s LIMIT 1", (username,))
            row_user = cur.fetchone()
            if row_user:
                errors["username"] = "ชื่อผู้ใช้นี้ถูกใช้งานแล้ว"

            # เช็ค email ซ้ำ
            cur.execute("SELECT user_id, email_verified FROM tb_users WHERE email=%s LIMIT 1", (email,))
            row_email = cur.fetchone()
            if row_email:
                errors["email"] = "อีเมลนี้ถูกใช้งานแล้ว"

            if errors:
                cur.close()
                return render_template("register.html", errors=errors, form=form), 409

            # insert user
            cur2 = conn.cursor()
            cur2.execute("""
                INSERT INTO tb_users
                (username, email, password, gender, birthday, occupation, income,
                 prefer_mode, bedroom_prefer, prefer_nearby, home_lat, home_lng, role, email_verified)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'user',0)
            """, (
                username, email, password, gender, birthday_value, occupation_value, income_value,
                prefer_mode_value, bedroom_prefer_value, prefer_nearby_value, home_lat_value, home_lng_value
            ))
            conn.commit()
            user_id = cur2.lastrowid
            cur2.close()

            # สร้าง verify token
            token = secrets.token_urlsafe(32)
            token_hash = sha256(token)
            expires_at = datetime.now() + timedelta(minutes=VERIFY_EXPIRE_MINUTES)

            cur3 = conn.cursor()
            cur3.execute("""
                INSERT INTO tb_email_verifications (user_id, token_hash, expires_at)
                VALUES (%s, %s, %s)
            """, (user_id, token_hash, expires_at))
            conn.commit()
            cur3.close()

            # ส่งเมล verify
            try:
                send_verify_email(email, token)
            except Exception as e:
                print("VERIFY MAIL ERROR:", e)

            cur.close()

        finally:
            conn.close()

        flash(
            f"สมัครสมาชิกสำเร็จ! กรุณายืนยันอีเมลภายใน {VERIFY_EXPIRE_MINUTES} นาที มิฉะนั้นบัญชีจะถูกลบอัตโนมัติ",
            "success"
        )
        return redirect(url_for("login"))

    return render_template("register.html", errors={}, form={})



# สำหรับverify
@app.route("/verify-email/<token>")
def verify_email(token):
    token_hash = sha256(token)

    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)

    cur.execute("""
        SELECT id AS ver_id, user_id, expires_at, used_at
        FROM tb_email_verifications
        WHERE token_hash=%s
        ORDER BY id DESC
        LIMIT 1
    """, (token_hash,))
    row = cur.fetchone()

    now = datetime.now()

    # ไม่เจอ token
    if not row:
        cur.close()
        conn.close()
        flash("ลิงก์ยืนยันอีเมลไม่ถูกต้อง", "danger")
        return redirect(url_for("login"))

    # ใช้ไปแล้ว
    if row["used_at"] is not None:
        cur.close()
        conn.close()
        flash("ลิงก์นี้ถูกใช้งานไปแล้ว", "warning")
        return redirect(url_for("login"))

    # หมดอายุ -> ลบ token + ลบ user ถ้ายังไม่ verify
    if row["expires_at"] < now:
        user_id = row["user_id"]
        cur.close()

        cur2 = conn.cursor()
        cur2.execute("DELETE FROM tb_email_verifications WHERE user_id=%s", (user_id,))
        cur2.execute("DELETE FROM tb_users WHERE user_id=%s AND email_verified=0", (user_id,))
        conn.commit()
        cur2.close()
        conn.close()

        flash("ลิงก์ยืนยันหมดอายุแล้ว และระบบได้ลบบัญชีที่ยังไม่ยืนยันออกเรียบร้อย", "danger")
        return redirect(url_for("register"))

    # ยังไม่หมดอายุ -> verify สำเร็จ
    cur2 = conn.cursor()
    cur2.execute("UPDATE tb_users SET email_verified=1 WHERE user_id=%s", (row["user_id"],))
    cur2.execute(
        "UPDATE tb_email_verifications SET used_at=%s WHERE id=%s",
        (datetime.now(), row["ver_id"])
    )
    conn.commit()
    cur2.close()

    cur.close()
    conn.close()
    flash("ยืนยันอีเมลสำเร็จแล้ว กรุณาเข้าสู่ระบบ", "success")
    return redirect(url_for("login"))



# เช็ค verify
@app.route("/api/public/register/check")
def api_register_check():
    username = (request.args.get("username", "") or "").strip()
    email = (request.args.get("email", "") or "").strip().lower()

    conn = get_db_connection()
    cur = conn.cursor()

    username_taken = False
    email_taken = False

    if username:
        cur.execute("SELECT 1 FROM tb_users WHERE username=%s LIMIT 1", (username,))
        username_taken = cur.fetchone() is not None

    if email:
        cur.execute("SELECT 1 FROM tb_users WHERE email=%s LIMIT 1", (email,))
        email_taken = cur.fetchone() is not None

    cur.close()
    conn.close()
    return jsonify({"username_taken": username_taken, "email_taken": email_taken})



# ส่วนของลืมรหัสรผ่าน
@app.route("/forgot-password", methods=["GET", "POST"])
def forgot_password():
    if request.method == "POST":
        email = (request.form.get("email", "") or "").strip().lower()
       
        # กันเดาอีเมลในระบบ
        flash("ถ้ามีอีเมลนี้ในระบบ เราจะส่งลิงก์สำหรับตั้งรหัสผ่านใหม่ให้", "success")

        if email:
            conn = get_db_connection()
            try:
                cur = conn.cursor(dictionary=True)
                cur.execute("SELECT user_id, email FROM tb_users WHERE email=%s LIMIT 1", (email,))
                user = cur.fetchone()

                # ถ้าเจอสร้าง token ละ บันทึกลงTable tb_password_resets
                if user:
                    token = secrets.token_urlsafe(32)
                    token_hash = sha256(token)
                    expires_at = datetime.now() + timedelta(minutes=15)

                    cur2 = conn.cursor()
                    cur2.execute("""
                        INSERT INTO tb_password_resets (user_id, token_hash, expires_at)
                        VALUES (%s, %s, %s)
                    """, (user["user_id"], token_hash, expires_at))
                    conn.commit()
                    cur2.close()



                    # สร้างลิ้งไปหน้า reset 
                    reset_link = url_for("reset_password", token=token, _external=True)

                    msg = Message(
                        subject="ลิงก์ตั้งรหัสผ่านใหม่",
                        recipients=[email],
                    )

                    # ✅ plain-text สำรอง
                    msg.body = f"""คุณได้ร้องขอตั้งรหัสผ่านใหม่

                    กดลิงก์นี้เพื่อดำเนินการ (หมดอายุ 15 นาที):
                    {reset_link}

                    หากคุณไม่ได้ร้องขอ สามารถละเว้นอีเมลนี้ได้
                    """

                    # ✅ HTML จากไฟล์ template แยก
                    msg.html = render_template(
                        "email/reset_password_email.html",
                        reset_link=reset_link,
                        minutes=15,
                        year=datetime.now().year
                    )

                    try:
                        mail.send(msg)
                    except Exception as e:
                        print("MAIL ERROR:", e)

                cur.close()
            finally:
                conn.close()

        return redirect(url_for("forgot_password"))

    return render_template("forgot_password.html")



# ส่วน Re pass
@app.route("/reset-password/<token>", methods=["GET", "POST"])
def reset_password(token):
    token_hash = sha256(token)

    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)

    cur.execute("""
        SELECT id AS reset_id, user_id, expires_at, used_at
        FROM tb_password_resets
        WHERE token_hash=%s
        ORDER BY id DESC
        LIMIT 1
    """, (token_hash,))
    row = cur.fetchone()

    # ตรวจว่า token ใช้ได้ไหม (valid / expired / used)
    now = datetime.now()
    if (not row) or (row["used_at"] is not None) or (row["expires_at"] < now):
        cur.close(); conn.close()
        flash("ลิงก์ไม่ถูกต้องหรือหมดอายุแล้ว กรุณาขอใหม่", "danger")
        return redirect(url_for("forgot_password"))


    # ผู้ใช้ส่งรหัสผ่านใหม่
    if request.method == "POST":
        pw1 = request.form.get("new_password", "").strip()
        pw2 = request.form.get("confirm_password", "").strip()

        if len(pw1) < 8:
            flash("รหัสผ่านต้องมีความยาวอย่างน้อย 8 ตัวอักษร", "danger")
            return redirect(request.url)
        if pw1 != pw2:
            flash("รหัสผ่านไม่ตรงกัน", "danger")
            return redirect(request.url)
        



    # อัปเดตรหัสผ่านใน tb_users + mark token ว่าใช้แล้ว
        cur2 = conn.cursor()
        cur2.execute("UPDATE tb_users SET password=%s WHERE user_id=%s", (pw1, row["user_id"]))
        cur2.execute("UPDATE tb_password_resets SET used_at=%s WHERE id=%s", (datetime.now(), row["reset_id"]))
        conn.commit()
        cur2.close()
        cur.close(); conn.close()

        flash("เปลี่ยนรหัสผ่านสำเร็จแล้ว กรุณาเข้าสู่ระบบ", "success")
        return redirect(url_for("login"))
    cur.close(); conn.close()

    
    return render_template("reset_password.html")


# ============================================================
# ROUTES: AUTH (Admin)
# ============================================================

# ------------------------------------------------------------
# Route: /admin/login  |  methods: GET, POST
# Handler: admin_login
# หน้า/เทมเพลตที่เกี่ยวข้อง: templates/admin_login.html
# ประเภทการตอบกลับ: PAGE/HTML
# ------------------------------------------------------------
@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    if session.get("user_id") and session.get("role") == "admin":
        return redirect(url_for("admin_dashboard"))

    if request.method == "POST":
        login_input = request.form.get("login", "").strip()
        password = request.form.get("password", "").strip()

        if not login_input or not password:
            flash("กรุณากรอกอีเมล/ชื่อผู้ใช้ และรหัสผ่าน", "danger")
            return redirect(url_for("admin_login"))

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            "SELECT user_id, username, email, password, role FROM tb_users WHERE email=%s OR username=%s LIMIT 1",
            (login_input, login_input)
        )
        user = cursor.fetchone()
        cursor.close()
        conn.close()

        if not user or user.get("password") != password or user.get("role") != "admin":
            flash("เข้าสู่ระบบแอดมินไม่สำเร็จ (บัญชีไม่ใช่แอดมินหรือรหัสผ่านไม่ถูกต้อง)", "danger")
            return redirect(url_for("admin_login"))

        session["user_id"] = user["user_id"]
        session["role"] = user["role"]
        session["user_name"] = user.get("username", "")

        flash("เข้าสู่ระบบแอดมินสำเร็จ ✅", "success")
        return redirect(url_for("admin_dashboard"))

    return render_template("admin_login.html")

# ------------------------------------------------------------
# Route: /admin/logout  |  methods: GET
# Handler: admin_logout
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/admin/logout")
def admin_logout():
    session.clear()
    flash("ออกจากระบบแอดมินเรียบร้อยแล้ว", "success")
    return redirect(url_for("admin_login"))


# ============================================================
# ROUTES: PROJECTS & HOME
# ============================================================

# ------------------------------------------------------------
# Route: /home  |  methods: GET
# Handler: home
# หน้า/เทมเพลตที่เกี่ยวข้อง: templates/home.html
# ประเภทการตอบกลับ: PAGE/HTML
# ------------------------------------------------------------
@app.route("/home")
def home():
    r = login_required()
    if r is not True:
        return r

    sql_where, params, filters_obj = build_project_filters()

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(f"""
        SELECT p.project_id, p.name, p.district, p.location, p.common_sqm, p.room_type, p.cover_image_path
        FROM tb_projects p
        {sql_where}
        ORDER BY p.project_id DESC
        LIMIT 12
    """, tuple(params))
    projects = cursor.fetchall()
    cursor.close()
    conn.close()

    projects = normalize_rows(projects)
    projects_json = json.dumps(projects, ensure_ascii=False)
    filters_json = json.dumps(filters_obj, ensure_ascii=False)

    return render_template("home.html", projects_json=projects_json, filters_json=filters_json)

# ============================================================
# ✅ Private APIs (ต้องล็อกอิน)

# ============================================================

# ------------------------------------------------------------
# Route: /api/projects  |  methods: GET
# Handler: api_projects
# ประเภทการตอบกลับ: API/JSON
# ------------------------------------------------------------
@app.route("/api/projects")
def api_projects():
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

    limit = int(request.args.get("limit", PER_LOAD))
    offset = int(request.args.get("offset", 0))
    sql_where, params, _ = build_project_filters()

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute(f"""
        SELECT p.project_id, p.name, p.district, p.location, p.common_sqm, p.room_type, p.cover_image_path
        FROM tb_projects p
        {sql_where}
        ORDER BY p.project_id DESC
        LIMIT %s OFFSET %s
    """, tuple(params + [limit, offset]))
    rows = cursor.fetchall()
    cursor.close()
    conn.close()

    return jsonify({"projects": normalize_rows(rows)})

# ------------------------------------------------------------
# Route: /api/projects/meta  |  methods: GET
# Handler: api_projects_meta
# ประเภทการตอบกลับ: API/JSON
# ------------------------------------------------------------
@app.route("/api/projects/meta")
def api_projects_meta():
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

    sql_where, params, _ = build_project_filters()
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(f"SELECT COUNT(*) FROM tb_projects p {sql_where}", tuple(params))
    total = cursor.fetchone()[0]
    cursor.close()
    conn.close()
    return jsonify({"total": total})

# ✅ helper: รวม 4 ขึ้นไปเป็น 4 (แสดงเป็น 4+)
def bucket_4plus(n):
    try:
        n = int(n)
    except:
        return None
    return 4 if n >= 4 else n

# ------------------------------------------------------------
# Route: /api/filters/options  |  methods: GET
# Handler: api_filters_options
# ประเภทการตอบกลับ: API/JSON
# ------------------------------------------------------------
@app.route("/api/filters/options")
def api_filters_options():
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

    conn = get_db_connection()
    cursor = conn.cursor()

    # districts
    cursor.execute("""
        SELECT DISTINCT district
        FROM tb_projects
        WHERE district IS NOT NULL AND district <> ''
        ORDER BY district
    """)
    districts = [r[0] for r in cursor.fetchall()]

    # room_types (tb_projects.room_type แตกเป็นค่าๆ)
    cursor.execute("SELECT room_type FROM tb_projects WHERE room_type IS NOT NULL AND room_type <> ''")
    rt_rows = cursor.fetchall()
    rt_set = set()
    for (rt,) in rt_rows:
        for x in str(rt).split(","):
            t = x.strip()
            if t:
                rt_set.add(t)
    room_types = sorted(list(rt_set))

    # nearbys (tb_projects.location แตกเป็นค่าๆ)
    cursor.execute("SELECT location FROM tb_projects WHERE location IS NOT NULL AND location <> ''")
    loc_rows = cursor.fetchall()
    near_set = set()
    for (loc,) in loc_rows:
        for x in str(loc).split(","):
            t = x.strip()
            if t:
                near_set.add(t)
    nearbys = sorted(list(near_set))

    # ✅ bedrooms/bathrooms จาก tb_listings (ประกาศจริง) + บังคับให้มี 1,2,3 เสมอ
    cursor.execute("SELECT bedrooms FROM tb_listings WHERE bedrooms IS NOT NULL AND bedrooms > 0")
    bed_set = set()
    for (b,) in cursor.fetchall():
        v = bucket_4plus(b)
        if v is not None:
            bed_set.add(int(v))

    cursor.execute("SELECT bathroom FROM tb_listings WHERE bathroom IS NOT NULL AND bathroom > 0")
    bath_set = set()
    for (b,) in cursor.fetchall():
        v = bucket_4plus(b)
        if v is not None:
            bath_set.add(int(v))

    # ✅ บังคับขั้นต่ำให้มี 1,2,3 เสมอ (เพื่อให้หน้าเว็บมีตัวเลือกครบ)
    bed_set.update([1, 2, 3])
    bath_set.update([1, 2, 3])

    bedrooms = sorted(list(bed_set))
    bathrooms = sorted(list(bath_set))
    cursor.close()
    conn.close()

    return jsonify({
        "districts": districts,
        "room_types": room_types,
        "nearbys": nearbys,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms
    })

# ------------------------------------------------------------
# Route: /api/projects/suggest  |  methods: GET
# Handler: api_projects_suggest
# ประเภทการตอบกลับ: API/JSON
# ------------------------------------------------------------
@app.route("/api/projects/suggest")
def api_projects_suggest():
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

    term = request.args.get("term", "").strip()
    if not term:
        return jsonify({"suggestions": []})

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT name
        FROM tb_projects
        WHERE name LIKE %s
        ORDER BY name
        LIMIT 10
    """, (f"{term}%",))
    suggestions = [r[0] for r in cursor.fetchall()]
    cursor.close()
    conn.close()

    return jsonify({"suggestions": suggestions})

# ------------------------------------------------------------
# Route: /api/projects/<int:project_id>/info  |  methods: GET
# Handler: api_project_info
# ประเภทการตอบกลับ: API/JSON
# ------------------------------------------------------------
@app.route("/api/projects/<int:project_id>/info")
def api_project_info(project_id):
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT project_id, name, district, location, common_sqm, room_type, facilities, p_lat, p_lng
        FROM tb_projects
        WHERE project_id=%s
        LIMIT 1
    """, (project_id,))
    p = cursor.fetchone()
    cursor.close()
    conn.close()

    if not p:
        return jsonify({"error": "not_found"}), 404

    p = {k: normalize_value(v) for k, v in p.items()}
    p["room_type_list"] = to_list(p.get("room_type"))
    p["location_list"] = to_list(p.get("location"))
    p["facilities_list"] = to_list(p.get("facilities"))
    return jsonify(p)

 

# สำหรับดูรายละเอียดProject
@app.route("/project/<int:project_id>")
def project_detail(project_id):
    r = login_required()
    if r is not True:
        return r

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT project_id, name, district, room_type, facilities, location,
               common_sqm, p_lat, p_lng, cover_image_path, created_at
        FROM tb_projects
        WHERE project_id = %s
        LIMIT 1
    """, (project_id,))
    project = cursor.fetchone()

    if not project:
        cursor.close()
        conn.close()
        flash("ไม่พบโครงการนี้", "danger")
        return redirect(url_for("home"))

    cursor.execute("""
        SELECT home_lat, home_lng
        FROM tb_users
        WHERE user_id=%s
        LIMIT 1
    """, (session["user_id"],))
    u = cursor.fetchone() or {}

    distance_km = None
    if (u.get("home_lat") is not None and u.get("home_lng") is not None
        and project.get("p_lat") is not None and project.get("p_lng") is not None):
        try:
            distance_km = round(
                haversine_km(
                    float(u["home_lat"]), float(u["home_lng"]),
                    float(project["p_lat"]), float(project["p_lng"])
                ), 2
            )
        except Exception:
            distance_km = None

    cursor.execute("""
        SELECT listing_id, listing_type, room_type, size_sqm, price,
               bedrooms, bathroom, description, approval_status, created_at
        FROM tb_listings
        WHERE project_id=%s AND approval_status='approved'
        ORDER BY created_at DESC
    """, (project_id,))
    listings = cursor.fetchall()

    cursor.execute("""
        SELECT AVG(rating) AS avg_rating, COUNT(*) AS rating_count
        FROM tb_rating
        WHERE project_id=%s
    """, (project_id,))
    rsum = cursor.fetchone() or {}
    avg_rating = rsum.get("avg_rating")
    rating_count = rsum.get("rating_count", 0)

    cursor.execute("""
        SELECT rating
        FROM tb_rating
        WHERE user_id=%s AND project_id=%s
        LIMIT 1
    """, (session["user_id"], project_id))
    myrow = cursor.fetchone()
    my_rating = myrow["rating"] if myrow else None

    cursor.close()
    conn.close()

    project["room_type_list"] = to_list(project.get("room_type"))
    project["facilities_list"] = to_list(project.get("facilities"))
    project["location_list"] = to_list(project.get("location"))

    project = {k: normalize_value(v) for k, v in project.items()}
    listings = normalize_rows(listings)

    sale_list = [x for x in listings if str(x.get("listing_type", "")).lower() == "sale"]
    rent_list = [x for x in listings if str(x.get("listing_type", "")).lower() == "rent"]

    avg_num = float(avg_rating) if avg_rating is not None else None
    avg_show = round(avg_num, 2) if avg_num is not None else None

    return render_template(
        "project_detail.html",
        project=project,
        distance_km=distance_km,
        sale_list=sale_list,
        rent_list=rent_list,
        avg_rating=avg_show,
        rating_count=int(rating_count or 0),
        my_rating=my_rating
    )

# ------------------------------------------------------------
# Route: /api/projects/<int:project_id>/rating  |  methods: GET, POST
# Handler: api_project_rating
# ประเภทการตอบกลับ: API/JSON
# ------------------------------------------------------------
@app.route("/api/projects/<int:project_id>/rating", methods=["GET", "POST"])
def api_project_rating(project_id):
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

    user_id = session["user_id"]
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    if request.method == "GET":
        cursor.execute("""
            SELECT AVG(rating) AS avg_rating, COUNT(*) AS rating_count
            FROM tb_rating
            WHERE project_id=%s
        """, (project_id,))
        rsum = cursor.fetchone() or {}

        cursor.execute("""
            SELECT rating
            FROM tb_rating
            WHERE user_id=%s AND project_id=%s
            LIMIT 1
        """, (user_id, project_id))
        myrow = cursor.fetchone()

        cursor.close()
        conn.close()

        avg = rsum.get("avg_rating")
        avg_num = float(avg) if avg is not None else None
        return jsonify({
            "avg_rating": round(avg_num, 2) if avg_num is not None else None,
            "rating_count": int(rsum.get("rating_count", 0) or 0),
            "my_rating": myrow["rating"] if myrow else None
        })

    data = request.get_json(silent=True) or {}
    try:
        rating = int(data.get("rating"))
    except Exception:
        cursor.close()
        conn.close()
        return jsonify({"error": "rating must be int"}), 400

    if rating < 1 or rating > 5:
        cursor.close()
        conn.close()
        return jsonify({"error": "rating must be 1..5"}), 400

    cursor.execute("""
        SELECT room_type, facilities, location, district
        FROM tb_projects
        WHERE project_id=%s
        LIMIT 1
    """, (project_id,))
    p = cursor.fetchone()
    if not p:
        cursor.close()
        conn.close()
        return jsonify({"error": "project not found"}), 404

    room_type = p.get("room_type")
    facilities = p.get("facilities")
    location = p.get("location")
    district = p.get("district")

    cursor2 = conn.cursor()
    cursor2.execute("""
        INSERT INTO tb_rating (user_id, project_id, rating, room_type, facilities, location, district)
        VALUES (%s,%s,%s,%s,%s,%s,%s)
        ON DUPLICATE KEY UPDATE
            rating=VALUES(rating),
            room_type=VALUES(room_type),
            facilities=VALUES(facilities),
            location=VALUES(location),
            district=VALUES(district),
            created_at=CURRENT_TIMESTAMP
    """, (user_id, project_id, rating, room_type, facilities, location, district))
    conn.commit()
    cursor2.close()

    cursor.execute("""
        SELECT AVG(rating) AS avg_rating, COUNT(*) AS rating_count
        FROM tb_rating
        WHERE project_id=%s
    """, (project_id,))
    rsum = cursor.fetchone() or {}

    cursor.close()
    conn.close()

    avg = rsum.get("avg_rating")
    avg_num = float(avg) if avg is not None else None

    return jsonify({
        "ok": True,
        "my_rating": rating,
        "avg_rating": round(avg_num, 2) if avg_num is not None else None,
        "rating_count": int(rsum.get("rating_count", 0) or 0)
    })

# ============================================================
# Map (Private)

# ============================================================

# ------------------------------------------------------------
# Route: /map  |  methods: GET
# Handler: map_page
# หน้า/เทมเพลตที่เกี่ยวข้อง: templates/map.html
# ประเภทการตอบกลับ: PAGE/HTML
# ------------------------------------------------------------
@app.route("/map")
def map_page():
    r = login_required()
    if r is not True:
        return r

    mode = request.args.get("mode", "near").strip().lower()
    km_raw = request.args.get("km", "5").strip()

    try:
        km = float(km_raw)
        if km <= 0:
            km = 5.0
    except:
        km = 5.0

    if mode not in ("near", "all"):
        mode = "near"

    return render_template("map.html", mode=mode, km=km)

# ------------------------------------------------------------
# Route: /api/projects/map  |  methods: GET
# Handler: api_projects_map
# ประเภทการตอบกลับ: API/JSON
# ------------------------------------------------------------
@app.route("/api/projects/map")
def api_projects_map():
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

    user_id = session["user_id"]
    mode = request.args.get("mode", "near").strip().lower()
    km_raw = request.args.get("km", "5").strip()

    try:
        km = float(km_raw)
        if km <= 0:
            km = 5.0
    except:
        km = 5.0

    if mode not in ("near", "all"):
        mode = "near"

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT home_lat, home_lng
        FROM tb_users
        WHERE user_id=%s
        LIMIT 1
    """, (user_id,))
    u = cursor.fetchone() or {}
    home_lat = u.get("home_lat")
    home_lng = u.get("home_lng")

    home = None
    try:
        if home_lat is not None and home_lng is not None:
            home = {"lat": float(home_lat), "lng": float(home_lng)}
    except:
        home = None

    cursor.execute("""
        SELECT project_id, name, district, p_lat, p_lng, room_type, cover_image_path
        FROM tb_projects
        WHERE p_lat IS NOT NULL AND p_lng IS NOT NULL
        ORDER BY project_id DESC
    """)
    rows = cursor.fetchall()

    cursor.close()
    conn.close()

    rows = normalize_rows(rows)

    out = []
    for p in rows:
        try:
            plat = float(p.get("p_lat"))
            plng = float(p.get("p_lng"))
        except:
            continue

            # จะเอาพิกัดบ้านผู้ใช้ไปเทียบกับพิกัดโครงการด้วย haversine_km
        dist = None
        if home:
            try:
                dist = haversine_km(home["lat"], home["lng"], plat, plng)
            except:
                dist = None

        # เก็บระยะไว้ในโครงการแต่ละตัว
        p["distance_km"] = round(dist, 2) if dist is not None else None
        out.append(p)

    # ถ้าเป็น near ละไม่มีพิกัดบ้าน ส่ง error
    if mode == "near":
        if not home:
            return jsonify({
                "projects": [],
                "mode": mode,
                "km": km,
                "home": None,
                "error": "ยังไม่มีพิกัด home_lat/home_lng ของผู้ใช้"
            })
    # กรองเฉพาะโครงการที่อยู่ในรัศมี กรองเฉพาะโครงการที่อยู่ในรัศมี
        out = [p for p in out if p["distance_km"] is not None and p["distance_km"] <= km]
        # เรียง ใกล้ ไป ไกล
        out.sort(key=lambda x: x["distance_km"])

    return jsonify({
        "projects": out,
        "mode": mode,
        "km": km,
        "home": home
    })
# ============================================================
# ROUTES: LISTINGS
# ============================================================

# ------------------------------------------------------------
# Route: /listings  |  methods: GET
# Handler: listings_page
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/listings")
def listings_page():
    r = login_required()
    if r is not True:
        return r

    # ✅ รับค่าที่ส่งมาจากหน้าเว็บ
    typ = (request.args.get("type") or "all").strip().lower()   # all / sale / rent
    q = (request.args.get("q") or "").strip()

    # ✅ pagination คำนวณ offset = (page - 1) * per_page เพื่อบอก SQL ว่าจะข้ามข้อมูลไปกี่รายการก่อนดึงข้อมูลมาทำการ์ดในหน้านี้
    try:
        page = int(request.args.get("page", 1))
    except:
        page = 1
    if page < 1:
        page = 1
    per_page = PER_LOAD
    offset = (page - 1) * per_page

    # ✅ ราคา/พื้นที่
    min_price_raw = (request.args.get("min_price") or "").strip()
    max_price_raw = (request.args.get("max_price") or "").strip()
    min_size_raw  = (request.args.get("min_size") or "").strip()
    max_size_raw  = (request.args.get("max_size") or "").strip()

    # ✅ multi-select: "1, 2, 3+"
    bedrooms_raw  = (request.args.get("bedrooms") or "").strip()
    bathroom_raw  = (request.args.get("bathroom") or "").strip()

    # ✅ multi-select: room_types
    room_types_raw = (request.args.get("room_types") or "").strip()

   
 #parse_float()แปลงราคา/พื้นที่ให้เป็นตัวเลข
    def parse_float(s):
        if not s:
            return None
        try:
            return float(str(s).replace(",", "").strip())
        except:
            return None

# parse_csv_list() แยกค่าหลายตัวให้เป็น list
    def parse_csv_list(raw):
        if not raw:
            return []
        return [x.strip() for x in str(raw).split(",") if x.strip() and x.strip() != "ไม่ระบุ"]

    # parse_plus_token() เอาไว้แปลค่าแบบ 3+ ว่าหมายถึง >= 3 ไม่ใช่เท่ากับ 3 พอดี
    def parse_plus_token(tok):
        t = str(tok).strip()
        if not t:
            return None
        if t.endswith("+"):
            try:
                return ("ge", int(t[:-1]))
            except:
                return None
        try:
            return ("eq", int(t))
        except:
            return None
        
   
    # เอาค่าที่แปลงแล้วมาเก็บไว้ และเริ่มสร้างเงื่อนไข SQL
    min_price = parse_float(min_price_raw)
    max_price = parse_float(max_price_raw)
    min_size  = parse_float(min_size_raw)
    max_size  = parse_float(max_size_raw)

    bedrooms_list = parse_csv_list(bedrooms_raw)
    bathroom_list = parse_csv_list(bathroom_raw)
    room_types = parse_csv_list(room_types_raw)
    
    #หน้า listings จะแสดงเฉพาะประกาศที่อนุมัติแล้วเท่านั้น
    where = ["l.approval_status='approved'"] 
    params = []


    if typ in ("sale", "rent"):
        where.append("l.listing_type=%s")
        params.append(typ)

    if q:
        where.append("(p.name LIKE %s OR p.district LIKE %s OR l.room_type LIKE %s OR l.description LIKE %s)")
        params.extend([f"%{q}%", f"%{q}%", f"%{q}%", f"%{q}%"])

    if min_price is not None:
        where.append("l.price >= %s")
        params.append(min_price)
    if max_price is not None:
        where.append("l.price <= %s")
        params.append(max_price)

    if min_size is not None:
        where.append("l.size_sqm >= %s")
        params.append(min_size)
    if max_size is not None:
        where.append("l.size_sqm <= %s")
        params.append(max_size)

    bed_conds = []
    for tok in bedrooms_list:
        parsed = parse_plus_token(tok)
        if not parsed:
            continue
        mode, val = parsed
        if mode == "eq":
            bed_conds.append("l.bedrooms = %s")
            params.append(val)
        else:
            bed_conds.append("l.bedrooms >= %s")
            params.append(val)
    if bed_conds:
        where.append("(" + " OR ".join(bed_conds) + ")")

    bath_conds = []
    for tok in bathroom_list:
        parsed = parse_plus_token(tok)
        if not parsed:
            continue
        mode, val = parsed
        if mode == "eq":
            bath_conds.append("l.bathroom = %s")
            params.append(val)
        else:
            bath_conds.append("l.bathroom >= %s")
            params.append(val)
    if bath_conds:
        where.append("(" + " OR ".join(bath_conds) + ")")

    if room_types:
        likes = []
        for rt in room_types:
            likes.append("l.room_type LIKE %s")
            params.append(f"%{rt}%")
        where.append("(" + " OR ".join(likes) + ")")

    sql_where = "WHERE " + " AND ".join(where)

    # เตรียมเชื่อมฐานข้อมูล
    user_id = int(session.get("user_id"))
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    # ✅ 1) total_count สำหรับทำ (เหลืออีกกี่รายการ) + has_more
    cursor.execute(f"""
        SELECT COUNT(DISTINCT l.listing_id) AS c
        FROM tb_listings l
        JOIN tb_projects p ON p.project_id = l.project_id
        {sql_where}
    """, tuple(params))
    total_count = int((cursor.fetchone() or {}).get("c") or 0)

    # ✅ 2) ช่วงที่ดึง listing_id และข้อมูลอื่น ๆ ออกมาทำการ์ด
    cursor.execute(f"""
        SELECT
            l.listing_id, l.project_id, l.owner_user_id,
            u.username AS owner_name,
            l.listing_type, l.room_type,
            l.size_sqm, l.price, l.bedrooms, l.bathroom, l.description,
            l.created_at,

            p.name AS project_name, p.district, p.cover_image_path,

            CASE WHEN w.wishlist_id IS NULL THEN 0 ELSE 1 END AS is_saved
        FROM tb_listings l
        JOIN tb_projects p ON p.project_id = l.project_id
        JOIN tb_users u ON u.user_id = l.owner_user_id
        LEFT JOIN tb_wishlist w
               ON w.listing_id = l.listing_id
              AND w.user_id = %s
        {sql_where}
        ORDER BY l.created_at DESC
        LIMIT %s OFFSET %s
    """, tuple([user_id] + params + [per_page, offset]))
    rows = cursor.fetchall() or []
    cursor.close()
    conn.close()
    rows = normalize_rows(rows)


# เพิ่ม card_image และจัดรูปแบบ is_saved ก่อนส่งไปหน้า HTML
    fallback = "/static/image/no-image.jpg"
    for x in rows:
        img = fix_path(x.get("cover_image_path")) or fallback
        x["card_image"] = img
        try:
            x["is_saved"] = 1 if int(x.get("is_saved") or 0) == 1 else 0
        except:
            x["is_saved"] = 0

# คำนวณว่ามีข้อมูลเหลืออีกไหม และส่งทั้งหมดไปหน้า listings.html
    shown = offset + len(rows)
    has_more = shown < total_count
    return render_template(
        "listings.html",
        listings=rows,
        typ=typ,
        q=q,
        page=page,
        per_load=per_page,
        total_count=total_count,
        has_more=has_more
    )

# ------------------------------------------------------------
# Route: /listing/<int:listing_id>  |  methods: GET
# Handler: listing_detail
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/listing/<int:listing_id>")
def listing_detail(listing_id):
    r = login_required()
    if r is not True:
        return r

    user_id = int(session.get("user_id"))

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    # 1) ข้อมูลประกาศหลัก
    cursor.execute("""
        SELECT
            l.listing_id, l.project_id, l.owner_user_id,
            l.listing_type, l.room_type, l.size_sqm, l.price,
            l.bedrooms, l.bathroom, l.description, l.created_at, l.approval_status,
            p.name AS project_name, p.district, p.location, p.p_lat, p.p_lng, p.cover_image_path,
            u.username AS owner_name
        FROM tb_listings l
        JOIN tb_projects p ON p.project_id = l.project_id
        LEFT JOIN tb_users u ON u.user_id = l.owner_user_id
        WHERE l.listing_id = %s
        LIMIT 1
    """, (listing_id,))
    listing = cursor.fetchone()

    if not listing:
        cursor.close()
        conn.close()
        flash("ไม่พบประกาศนี้", "danger")
        return redirect(url_for("listings_page"))

    if str(listing.get("approval_status", "")).lower() != "approved":
        cursor.close()
        conn.close()
        flash("ประกาศนี้ยังไม่ผ่านการอนุมัติ", "warning")
        return redirect(url_for("listings_page"))

    # 2) รูปประกาศหลัก (หลายรูป)
    cursor.execute("""
        SELECT image_path
        FROM tb_listing_images
        WHERE listing_id = %s
        ORDER BY sort_order ASC, image_id ASC
    """, (listing_id,))
    img_rows = cursor.fetchall() or []

    images = []
    for rr in img_rows:
        url = fix_path(rr.get("image_path"))
        if url:
            images.append({"image_url": url})

    # 3) is_saved ของประกาศหลัก
    cursor.execute("""
        SELECT 1
        FROM tb_wishlist
        WHERE user_id=%s AND listing_id=%s
        LIMIT 1
    """, (user_id, listing_id))
    is_saved = cursor.fetchone() is not None

    # 4) “ประกาศอื่น ๆ ในโครงการนี้”
    project_id = listing.get("project_id")
    cursor.execute("""
        SELECT
            l.listing_id, l.project_id, l.owner_user_id,
            l.listing_type, l.room_type, l.size_sqm, l.price,
            l.bedrooms, l.bathroom, l.created_at,

            p.name AS project_name, p.district, p.cover_image_path,
            u.username AS owner_name,

            (
              SELECT image_path
              FROM tb_listing_images
              WHERE listing_id = l.listing_id
              ORDER BY sort_order ASC, image_id ASC
              LIMIT 1
            ) AS listing_cover,

            CASE WHEN w.wishlist_id IS NULL THEN 0 ELSE 1 END AS is_saved

        FROM tb_listings l
        JOIN tb_projects p ON p.project_id = l.project_id
        LEFT JOIN tb_users u ON u.user_id = l.owner_user_id
        LEFT JOIN tb_wishlist w
               ON w.listing_id = l.listing_id
              AND w.user_id = %s
        WHERE l.approval_status='approved'
          AND l.project_id=%s
          AND l.listing_id <> %s
        ORDER BY l.created_at DESC
        LIMIT 12
    """, (user_id, project_id, listing_id))
    similars = cursor.fetchall() or []

    cursor.close()
    conn.close()

    listing = {k: normalize_value(v) for k, v in listing.items()}

    fallback = "/static/image/no-image.jpg"

    # ✅ สำคัญมาก: ทำ card_image ให้ listing เพื่อเอาไปเก็บ recent_views
    if images and len(images) > 0 and images[0].get("image_url"):
        listing["card_image"] = images[0]["image_url"]       # รูปแรกของ “ประกาศ”
    else:
        listing["card_image"] = fix_path(listing.get("cover_image_path")) or fallback  # fallback เป็นรูปโครงการ/รูป no-image

    # ✅ ทำรูป + is_saved ให้ similars
    for s in similars:
        img = fix_path(s.get("listing_cover")) or fix_path(s.get("cover_image_path")) or fallback
        s["card_image"] = img
        try:
            s["is_saved"] = 1 if int(s.get("is_saved") or 0) == 1 else 0
        except:
            s["is_saved"] = 0

    similars = normalize_rows(similars)

    return render_template(
        "listing_detail.html",
        listing=listing,
        images=images,
        similars=similars,
        is_saved=is_saved
    )

# ============================================================
# ✅ Create Listing (Private) + Upload images/docs

# ============================================================

# ------------------------------------------------------------
# Route: /listing/new  |  methods: GET, POST
# Handler: listing_new
# หน้า/เทมเพลตที่เกี่ยวข้อง: templates/add_listing.html
# ประเภทการตอบกลับ: PAGE/HTML
# ------------------------------------------------------------
@app.route("/listing/new", methods=["GET", "POST"])
def listing_new():
    r = login_required()
    if r is not True:
        return r

    ensure_upload_dirs()

    if request.method == "POST":
        owner_user_id = session["user_id"]

        project_id = request.form.get("project_id", "").strip()
        listing_type = request.form.get("listing_type", "").strip().lower()  # rent / sale
        room_type = request.form.get("room_type", "").strip()

        size_sqm = request.form.get("size_sqm", "").strip()
        price = request.form.get("price", "").strip()
        bedrooms = request.form.get("bedrooms", "").strip()
        bathroom = request.form.get("bathroom", "").strip()
        description = request.form.get("description", "").strip()

        if not project_id or listing_type not in ("rent", "sale") or not price:
            flash("กรุณากรอกข้อมูลให้ครบ (โครงการ/ประเภท/ราคา)", "danger")
            return redirect(url_for("listing_new"))

        try:
            project_id_int = int(project_id)
        except:
            flash("project_id ไม่ถูกต้อง", "danger")
            return redirect(url_for("listing_new"))

# แปลง size_sqm เป็นตัวเลข
        size_val = None
        if size_sqm:
            try:
                size_val = float(size_sqm)
            except:
                flash("ขนาดห้องต้องเป็นตัวเลข", "danger")
                return redirect(url_for("listing_new"))

# แปลง price เป็นตัวเลข
        try:
            price_val = float(price)
        except:
            flash("ราคาต้องเป็นตัวเลข", "danger")
            return redirect(url_for("listing_new"))

# แปลง bedrooms / bathroom เป็นจำนวนเต็ม
        bed_val = None
        if bedrooms != "":
            try:
                bed_val = int(bedrooms)
            except:
                flash("จำนวนห้องนอนต้องเป็นตัวเลข", "danger")
                return redirect(url_for("listing_new"))

        bath_val = None
        if bathroom != "":
            try:
                bath_val = int(bathroom)
            except:
                flash("จำนวนห้องน้ำต้องเป็นตัวเลข", "danger")
                return redirect(url_for("listing_new"))


    # รับไฟล์ที่อัปโหลด
        image_files = request.files.getlist("images")      # multiple
        ownership_doc = request.files.get("ownership_doc") # single
        utility_bill = request.files.get("utility_bill")   # single
        other_docs = request.files.getlist("other_docs")   # multiple

        conn = get_db_connection()
        cur = conn.cursor(dictionary=True)

        # เชื่อมฐานข้อมูล และเช็คว่าโครงการมีอยู่จริงไหม
        cur.execute("""
            SELECT project_id, room_type, name
            FROM tb_projects
            WHERE project_id=%s
            LIMIT 1
        """, (project_id_int,))
        p = cur.fetchone()
        if not p:
            cur.close()
            conn.close()
            flash("ไม่พบโครงการที่เลือก", "danger")
            return redirect(url_for("listing_new"))

    # เช็คว่า room_type ที่เลือกตรงกับโครงการหรือไม่
        allowed_room_types = to_list(p.get("room_type"))
        if room_type and allowed_room_types:
            if room_type not in allowed_room_types:
                cur.close()
                conn.close()
                flash("ชนิดห้องที่เลือกไม่ตรงกับชนิดห้องของโครงการจริง", "danger")
                return redirect(url_for("listing_new"))

        try:
            cur2 = conn.cursor()

    # เริ่มบันทึกประกาศลง tb_listings
            cur2.execute("""
                INSERT INTO tb_listings
                    (project_id, owner_user_id, listing_type, room_type, size_sqm, price,
                     bedrooms, bathroom, description, approval_status, approved_by, reject_reason)
                VALUES
                    (%s,%s,%s,%s,%s,%s,%s,%s,%s,'pending',NULL,NULL)
            """, (
                project_id_int, owner_user_id, listing_type,
                room_type if room_type else None,
                size_val, price_val,
                bed_val, bath_val,
                description if description else None
            ))
            listing_id = cur2.lastrowid

        # บันทึกรูปภาพประกาศ
            saved_images = save_files_uuid(image_files, LISTING_IMAGES_DIR, ALLOWED_IMAGE_EXT, prefix="img")
            if saved_images:
                sort = 1
                for path in saved_images:
                    cur2.execute("""
                        INSERT INTO tb_listing_images (listing_id, image_path, sort_order)
                        VALUES (%s,%s,%s)
                    """, (listing_id, path, sort))
                    sort += 1

            # บันทึกเอกสารสิทธิ์
            path_owner = save_file_uuid(ownership_doc, LISTING_DOCS_DIR, ALLOWED_DOC_EXT, prefix="own")
            if path_owner:
                cur2.execute("""
                    INSERT INTO tb_listing_documents (listing_id, doc_type, file_path, note)
                    VALUES (%s,'ownership_doc',%s,%s)
                """, (listing_id, path_owner, "เอกสารสิทธิ์"))


            # บันทึกบิลค่าน้ำ/ค่าไฟ
            path_util = save_file_uuid(utility_bill, LISTING_DOCS_DIR, ALLOWED_DOC_EXT, prefix="util")
            if path_util:
                cur2.execute("""
                    INSERT INTO tb_listing_documents (listing_id, doc_type, file_path, note)
                    VALUES (%s,'utility_bill',%s,%s)
                """, (listing_id, path_util, "บิลค่าน้ำ/ค่าไฟ"))


            # บันทึกเอกสารอื่นๆ หลายไฟล์
            other_paths = save_files_uuid(other_docs, LISTING_DOCS_DIR, ALLOWED_DOC_EXT, prefix="doc")
            for op in other_paths:
                cur2.execute("""
                    INSERT INTO tb_listing_documents (listing_id, doc_type, file_path, note)
                    VALUES (%s,'other',%s,%s)
                """, (listing_id, op, "เอกสารอื่นๆ"))

            conn.commit()
            cur2.close()

        except mysql.connector.Error as err:
            conn.rollback()
            cur.close()
            conn.close()
            flash(f"ส่งประกาศไม่สำเร็จ: {err}", "danger")
            return redirect(url_for("listing_new"))
        

# ปิดการเชื่อมต่อ และแจ้งว่าส่งสำเร็จ
        cur.close()
        conn.close()
        flash("ส่งประกาศเรียบร้อย ✅ รอแอดมินอนุมัติ", "success")
        return redirect(url_for("home"))

    # ส่วน GET สำหรับเปิดหน้าฟอร์ม
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT project_id, name
        FROM tb_projects
        ORDER BY name
    """)
    projects = cursor.fetchall()
    cursor.close()
    conn.close()

    return render_template("add_listing.html", projects=normalize_rows(projects))

# ------------------------------------------------------------
# Route: /my/listings  |  methods: GET
# Handler: my_listings
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/my/listings")
def my_listings():
    r = login_required()
    if r is not True:
        return r

    user_id = session["user_id"]
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    # =========================
    # 1) ประกาศของผู้ใช้

    # =========================
    cursor.execute("""
        SELECT
            l.listing_id,
            l.project_id,
            p.name AS project_name,
            l.listing_type,
            l.room_type,
            l.size_sqm,
            l.price,
            l.bedrooms,
            l.bathroom,
            l.approval_status,
            l.reject_reason,
            l.created_at
        FROM tb_listings l
        JOIN tb_projects p ON p.project_id = l.project_id
        WHERE l.owner_user_id=%s
        ORDER BY l.created_at DESC
    """, (user_id,))
    listings = cursor.fetchall() or []

    # =========================
    # 2) โครงการที่ผู้ใช้ขอเสนอ

    # =========================
    cursor.execute("""
        SELECT
            r.request_id,
            r.name,
            r.district,
            r.room_type,
            r.facilities,
            r.location,
            r.common_sqm,
            r.cover_image_path,
            r.status,
            r.admin_note,
            r.created_at,
            r.reviewed_at
        FROM tb_project_requests r
        WHERE r.user_id=%s
        ORDER BY r.created_at DESC
    """, (user_id,))
    project_requests = cursor.fetchall() or []

    cursor.close()
    conn.close()

    listings = normalize_rows(listings)
    project_requests = normalize_rows(project_requests)

    fallback = "/static/image/no-image.jpg"
    for x in project_requests:
        x["cover_image_url"] = fix_path(x.get("cover_image_path")) or fallback

    return render_template(
        "my_listings.html",
        listings=listings,
        project_requests=project_requests
    )

# ============================================================
# Project detail (Private) - แสดงเฉพาะ approved

# ============================================================

# ------------------------------------------------------------
# Route: /api/listings/map  |  methods: GET
# Handler: api_listings_map
# ประเภทการตอบกลับ: API/JSON
# ------------------------------------------------------------
@app.route("/api/listings/map")
def api_listings_map():
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

    q = (request.args.get("q") or "").strip()
    typ = (request.args.get("type") or "all").lower()

    min_price = (request.args.get("min_price") or "").strip()
    max_price = (request.args.get("max_price") or "").strip()
    min_size  = (request.args.get("min_size") or "").strip()
    max_size  = (request.args.get("max_size") or "").strip()

    bedrooms   = (request.args.get("bedrooms") or "").strip()
    bathroom   = (request.args.get("bathroom") or "").strip()
    room_types = (request.args.get("room_types") or "").strip()

    wh = ["l.approval_status='approved'"]
    params = []

    if q:
        wh.append("(p.name LIKE %s OR l.description LIKE %s)")
        like = f"%{q}%"
        params += [like, like]

    if typ in ("sale", "rent"):
        wh.append("LOWER(l.listing_type) = %s")
        params.append(typ)

    if min_price:
        wh.append("l.price >= %s"); params.append(min_price)
    if max_price:
        wh.append("l.price <= %s"); params.append(max_price)

    if min_size:
        wh.append("l.size_sqm >= %s"); params.append(min_size)
    if max_size:
        wh.append("l.size_sqm <= %s"); params.append(max_size)

    def parse_plus_list(raw):
        arr = [x.strip() for x in raw.split(",") if x.strip()]
        normals = [x for x in arr if x != "3+"]
        has3p = "3+" in arr
        return normals, has3p

    bed_normals, bed_has3p = parse_plus_list(bedrooms)
    if bed_normals or bed_has3p:
        sub = []
        if bed_normals:
            sub.append("l.bedrooms IN (" + ",".join(["%s"] * len(bed_normals)) + ")")
            params += bed_normals
        if bed_has3p:
            sub.append("l.bedrooms >= 3")
        wh.append("(" + " OR ".join(sub) + ")")

    bath_normals, bath_has3p = parse_plus_list(bathroom)
    if bath_normals or bath_has3p:
        sub = []
        if bath_normals:
            sub.append("l.bathroom IN (" + ",".join(["%s"] * len(bath_normals)) + ")")
            params += bath_normals
        if bath_has3p:
            sub.append("l.bathroom >= 3")
        wh.append("(" + " OR ".join(sub) + ")")

    if room_types:
        rts = [x.strip() for x in room_types.split(",") if x.strip()]
        if rts:
            wh.append("l.room_type IN (" + ",".join(["%s"] * len(rts)) + ")")
            params += rts

    where_sql = " AND ".join(wh) if wh else "1=1"

    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)

    # ✅ 1 หมุดต่อ 1 โครงการ
    cur.execute(f"""
        SELECT
          p.project_id,
          p.name AS project_name,
          p.district,
          p.p_lat AS lat,
          p.p_lng AS lng,

          COUNT(*) AS listing_count,
          MIN(l.price) AS min_price,
          MAX(l.price) AS max_price,
          MAX(l.created_at) AS last_created_at
        FROM tb_listings l
        JOIN tb_projects p ON p.project_id = l.project_id
        WHERE {where_sql}
          AND p.p_lat IS NOT NULL AND p.p_lng IS NOT NULL
        GROUP BY p.project_id, p.name, p.district, p.p_lat, p.p_lng
        ORDER BY last_created_at DESC
        LIMIT 1500
    """, params)

    rows = cur.fetchall() or []
    cur.close()
    conn.close()

    points = []
    for r in rows:
        try:
            lat = float(r["lat"])
            lng = float(r["lng"])
        except:
            continue

        points.append({
            "project_id": r["project_id"],
            "project_name": r.get("project_name"),
            "district": r.get("district"),
            "lat": lat,
            "lng": lng,
            "listing_count": int(r.get("listing_count") or 0),
            "min_price": float(r["min_price"]) if r.get("min_price") is not None else None,
            "max_price": float(r["max_price"]) if r.get("max_price") is not None else None,

            # ✅ จะให้กดแล้วไป “หน้าโครงการ” หรือ “หน้า listings ที่กรองด้วยชื่อโครงการ” ก็ได้
            "project_url": url_for("project_detail", project_id=r["project_id"]),
            "listings_url": url_for("listings_page") + "?q=" + (r.get("project_name") or "")
        })

    return jsonify({"count": len(points), "points": points})


# -----------------------
# Page: wishlist
# -----------------------

# ------------------------------------------------------------
# Route: /my/listings/<int:listing_id>/delete  |  methods: POST
# Handler: my_delete_listing
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/my/listings/<int:listing_id>/delete", methods=["POST"])
def my_delete_listing(listing_id):
    r = login_required()
    if r is not True:
        return r

    user_id = session["user_id"]
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)

    try:
        cur.execute("""
            SELECT listing_id, approval_status
            FROM tb_listings
            WHERE listing_id=%s AND owner_user_id=%s
            LIMIT 1
        """, (listing_id, user_id))
        row = cur.fetchone()

        if not row:
            flash("ไม่พบประกาศนี้", "danger")
            return redirect(url_for("my_listings"))

        status = str(row.get("approval_status") or "").lower()
        if status not in ("pending", "rejected"):
            flash("ลบได้เฉพาะประกาศที่ pending หรือ rejected", "warning")
            return redirect(url_for("my_listings"))

        cur2 = conn.cursor()
        cur2.execute("DELETE FROM tb_wishlist WHERE listing_id=%s", (listing_id,))
        cur2.execute("DELETE FROM tb_listing_documents WHERE listing_id=%s", (listing_id,))
        cur2.execute("DELETE FROM tb_listing_images WHERE listing_id=%s", (listing_id,))
        cur2.execute("DELETE FROM tb_listings WHERE listing_id=%s AND owner_user_id=%s", (listing_id, user_id))
        conn.commit()
        cur2.close()

        flash("ลบประกาศเรียบร้อยแล้ว", "success")
        return redirect(url_for("my_listings"))

    except mysql.connector.Error as err:
        conn.rollback()
        flash(f"ลบประกาศไม่สำเร็จ: {err}", "danger")
        return redirect(url_for("my_listings"))
    finally:
        cur.close()
        conn.close()

# ============================================================
# ROUTES: WISHLIST
# ============================================================

# ------------------------------------------------------------
# Route: /wishlist  |  methods: GET
# Handler: wishlist_page
# หน้า/เทมเพลตที่เกี่ยวข้อง: templates/wishlist.html
# ประเภทการตอบกลับ: PAGE/HTML
# ------------------------------------------------------------
@app.route("/wishlist")
def wishlist_page():
    r = login_required()
    if r is not True:
        return r

    user_id = int(session.get("user_id"))
    fallback = "/static/image/no-image.jpg"

    conn = get_db_connection()
    try:
        cur = conn.cursor(dictionary=True)
        cur.execute("""
            SELECT
              l.listing_id,
              l.listing_type,
              l.price,
              l.bedrooms,
              l.bathroom,
              l.room_type,
              l.size_sqm,

              p.project_id,
              p.name AS project_name,
              p.district,
              p.cover_image_path,

              u.username AS owner_name,

              (
                SELECT li.image_path
                FROM tb_listing_images li
                WHERE li.listing_id = l.listing_id
                ORDER BY li.sort_order ASC, li.image_id ASC
                LIMIT 1
              ) AS listing_cover

            FROM tb_wishlist w
            JOIN tb_listings l ON l.listing_id = w.listing_id
            LEFT JOIN tb_projects p ON p.project_id = l.project_id
            LEFT JOIN tb_users u ON u.user_id = l.owner_user_id
            WHERE w.user_id=%s
            ORDER BY w.created_at DESC
        """, (user_id,))
        listings = cur.fetchall() or []

        # ✅ สร้าง card_image ให้ชัวร์
        for x in listings:
            img = fix_path(x.get("listing_cover")) or fix_path(x.get("cover_image_path")) or fallback
            x["card_image"] = img

        return render_template("wishlist.html", listings=listings)
    finally:
        conn.close()

# -----------------------
# API: toggle wishlist
# -----------------------

# ------------------------------------------------------------
# Route: /api/wishlist/toggle  |  methods: POST
# Handler: api_wishlist_toggle
# ประเภทการตอบกลับ: API/JSON
# ------------------------------------------------------------
@app.route("/api/wishlist/toggle", methods=["POST"])
def api_wishlist_toggle():
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

# ดึง user_id จาก session และดึง listing_id จาก JSON ที่ frontend ส่งมา
    user_id = int(session.get("user_id"))
    data = request.get_json() or {}
    listing_id = data.get("listing_id")

    if not listing_id:
        return jsonify({"error": "listing_id_required"}), 400

    conn = get_db_connection()


    try:
        cur = conn.cursor(dictionary=True)

    # เช็คก่อนว่า user คนนี้เคยบันทึกประกาศนี้ไว้ใน wishlist หรือยัง
        cur.execute("""
            SELECT wishlist_id
            FROM tb_wishlist
            WHERE user_id=%s AND listing_id=%s
            LIMIT 1
        """, (user_id, int(listing_id)))
        row = cur.fetchone()

    # ถ้าเจออยู่แล้ว = ลบออกจาก wishlist
        if row:
            cur2 = conn.cursor()
            cur2.execute("DELETE FROM tb_wishlist WHERE wishlist_id=%s", (row["wishlist_id"],))
            conn.commit()
            return jsonify({"saved": False})
        
    # ถ้ายังไม่เคยมี = เพิ่มเข้า wishlist
        cur2 = conn.cursor()
        cur2.execute("""
            INSERT INTO tb_wishlist (user_id, listing_id)
            VALUES (%s, %s)
        """, (user_id, int(listing_id)))
        conn.commit()
        return jsonify({"saved": True})
    finally:
        conn.close()



# -----------------------
# API: remove (optional)
# -----------------------

# ------------------------------------------------------------
# Route: /api/wishlist/remove  |  methods: POST
# Handler: api_wishlist_remove
# ประเภทการตอบกลับ: API/JSON
# ------------------------------------------------------------
@app.route("/api/wishlist/remove", methods=["POST"])
def api_wishlist_remove():
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

    user_id = int(session.get("user_id"))
    data = request.get_json() or {}
    listing_id = data.get("listing_id")
    if not listing_id:
        return jsonify({"error": "listing_id_required"}), 400

    conn = get_db_connection()
    try:
        cur = conn.cursor()
        cur.execute("""
            DELETE FROM tb_wishlist
            WHERE user_id=%s AND listing_id=%s
        """, (user_id, int(listing_id)))
        conn.commit()
        return jsonify({"ok": True})
    finally:
        conn.close()

# ============================================================
# ROUTES: RECOMMENDATION
# ============================================================

# ------------------------------------------------------------
# Route: /recommend  |  methods: GET
# Handler: recommend_page
# หน้า/เทมเพลตที่เกี่ยวข้อง: templates/recommend.html
# ประเภทการตอบกลับ: PAGE/HTML
# ------------------------------------------------------------
@app.route("/recommend")
def recommend_page():
    r = login_required()
    if r is not True:
        return r
    return render_template("recommend.html")

# ------------------------------------------------------------
# Route: /api/recommend/projects  |  methods: POST
# Handler: api_recommend_projects
# ประเภทการตอบกลับ: API/JSON
# ------------------------------------------------------------
@app.route("/api/recommend/projects", methods=["POST"])
def api_recommend_projects():
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

    conn = None
    try:
        user_id = int(session.get("user_id"))
        data = request.get_json(silent=True) or {}

        top_n = MODEL_TOP_PROJECTS
        nearest_k = int(top_n)
        radius_km = 10.0

        # รับจาก frontend เฉพาะพิกัดที่เลือก
        selected_lat = data.get("selected_lat")
        selected_lng = data.get("selected_lng")

        try:
            selected_lat = float(selected_lat) if selected_lat not in (None, "", "null") else None
        except:
            selected_lat = None

        try:
            selected_lng = float(selected_lng) if selected_lng not in (None, "", "null") else None
        except:
            selected_lng = None

        conn = get_db_connection()

        # 1) พิกัดผู้ใช้จากโปรไฟล์
        urow = pd.read_sql_query("""
            SELECT home_lat, home_lng
            FROM tb_users
            WHERE user_id = %s
            LIMIT 1
        """, conn, params=(user_id,))

        u_lat = urow.iloc[0]["home_lat"] if not urow.empty else None
        u_lng = urow.iloc[0]["home_lng"] if not urow.empty else None

        # ใช้หมุดก่อน ถ้าไม่มีใช้โปรไฟล์
        ref_lat = selected_lat if selected_lat is not None else u_lat
        ref_lng = selected_lng if selected_lng is not None else u_lng
        location_source = "selected" if (selected_lat is not None and selected_lng is not None) else "profile"

        # 2) candidate projects
        projects_sql = """
            SELECT
                p.project_id,
                p.name AS project_name,
                p.district,
                p.room_type,
                p.facilities,
                p.location,
                p.cover_image_path,
                p.p_lat,
                p.p_lng
            FROM tb_projects p
        """
        projects = pd.read_sql_query(projects_sql, conn)

        for c in ["room_type", "facilities", "location"]:
            if c in projects.columns:
                projects[c] = projects[c].apply(split_csv)

        if projects.empty:
            return jsonify({
                "items": [],
                "meta": {
                    "filter_mode": "none",
                    "radius_km": radius_km,
                    "nearest_k": nearest_k,
                    "ref_lat": float(ref_lat) if ref_lat is not None else None,
                    "ref_lng": float(ref_lng) if ref_lng is not None else None,
                    "location_source": location_source,
                    "warning": None
                }
            }), 200

        # 3) distance
        def calc_dist(row):
            try:
                if ref_lat is None or ref_lng is None:
                    return None
                if row.get("p_lat") is None or row.get("p_lng") is None:
                    return None
                return haversine_km(
                    float(ref_lat), float(ref_lng),
                    float(row["p_lat"]), float(row["p_lng"])
                )
            except:
                return None

        projects["distance_km"] = projects.apply(calc_dist, axis=1)
        projects["distance_score"] = projects["distance_km"].apply(
            lambda d: distance_to_score(d, max_km=30.0, scale=7.0)
        )

        # 4) filter ชุดโครงการที่จะโชว์
        keep_project_ids = None
        filter_mode = "none"
        warning_msg = None

        if ref_lat is not None and ref_lng is not None:
            valid = projects[projects["distance_km"].notna()].copy()
            if not valid.empty:
                in_radius = valid[valid["distance_km"] <= radius_km].copy()

                if not in_radius.empty:
                    keep_project_ids = set(in_radius["project_id"].astype(int).tolist())
                    filter_mode = f"radius_{int(radius_km)}km"
                else:
                    nearest = valid.sort_values("distance_km", ascending=True).head(nearest_k)
                    keep_project_ids = set(nearest["project_id"].astype(int).tolist())
                    filter_mode = f"nearest_{nearest_k}"
                    warning_msg = "ไม่พบโครงการในพิกัดที่เลือก จึงแสดงที่ใกล้ที่สุด"

        # 5) ratings
        ratings_sql = """
            SELECT user_id, project_id, rating, room_type, facilities, location, district
            FROM tb_rating
        """
        ratings = pd.read_sql_query(ratings_sql, conn)

        def apply_output_filter(df: pd.DataFrame) -> pd.DataFrame:
            if keep_project_ids:
                tmp = df[df["project_id"].isin(list(keep_project_ids))].copy()
                if not tmp.empty:
                    return tmp
            return df

        # fallback 1: ไม่มี ratings เลย
        if ratings.empty:
            cand = apply_output_filter(projects.copy())
            out = cand.sort_values(["distance_score", "project_id"], ascending=[False, False]).head(top_n).copy()
            out["card_image"] = out["cover_image_path"].apply(lambda p: fix_path(p) or "/static/image/no-image.jpg")
            out["project_name"] = out["project_name"].fillna("")
            out["final_score"] = out["distance_score"]
            out["predicted_score"] = 0.0
            out["similarity_score"] = 0.0

            print_score_tables(user_id, out)

            items = out[[
                "project_id", "project_name", "district",
                "final_score", "predicted_score", "similarity_score",
                "distance_km", "distance_score", "card_image"
            ]].to_dict(orient="records")

            return jsonify({
                "items": items,
                "meta": {
                    "filter_mode": filter_mode,
                    "radius_km": radius_km,
                    "nearest_k": nearest_k,
                    "ref_lat": float(ref_lat) if ref_lat is not None else None,
                    "ref_lng": float(ref_lng) if ref_lng is not None else None,
                    "location_source": location_source,
                    "warning": warning_msg
                }
            }), 200

        for c in ["room_type", "facilities", "location"]:
            if c in ratings.columns:
                ratings[c] = ratings[c].apply(split_csv)

        user_ratings = ratings[ratings["user_id"] == user_id].copy()

        # fallback 2: user ยังไม่เคย rating
        if user_ratings.empty:
            cand = apply_output_filter(projects.copy())
            out = cand.sort_values(["distance_score", "project_id"], ascending=[False, False]).head(top_n).copy()
            out["card_image"] = out["cover_image_path"].apply(lambda p: fix_path(p) or "/static/image/no-image.jpg")
            out["project_name"] = out["project_name"].fillna("")
            out["final_score"] = out["distance_score"]
            out["predicted_score"] = 0.0
            out["similarity_score"] = 0.0

            print_score_tables(user_id, out)

            items = out[[
                "project_id", "project_name", "district",
                "final_score", "predicted_score", "similarity_score",
                "distance_km", "distance_score", "card_image"
            ]].to_dict(orient="records")

            return jsonify({
                "items": items,
                "meta": {
                    "filter_mode": filter_mode,
                    "radius_km": radius_km,
                    "nearest_k": nearest_k,
                    "ref_lat": float(ref_lat) if ref_lat is not None else None,
                    "ref_lng": float(ref_lng) if ref_lng is not None else None,
                    "location_source": location_source,
                    "warning": warning_msg
                }
            }), 200

        # 6) vocab
        room_vocab = build_vocab(projects["room_type"])
        fac_vocab = build_vocab(projects["facilities"])
        loc_vocab = build_vocab(projects["location"])
        district_vocab = sorted(projects["district"].dropna().astype(str).unique().tolist())
        if not district_vocab:
            district_vocab = ["__UNK__"]

        # 7) encode
        projects_enc = projects.copy()
        ratings_enc = ratings.copy()

        projects_enc = add_multi_hot(projects_enc, "room_type", room_vocab)
        projects_enc = add_multi_hot(projects_enc, "facilities", fac_vocab)
        projects_enc = add_multi_hot(projects_enc, "location", loc_vocab)

        ratings_enc = add_multi_hot(ratings_enc, "room_type", room_vocab)
        ratings_enc = add_multi_hot(ratings_enc, "facilities", fac_vocab)
        ratings_enc = add_multi_hot(ratings_enc, "location", loc_vocab)

        # 8) map ids
        proj_map, proj_list = make_id_map(projects_enc["project_id"])
        user_map, user_list = make_id_map(ratings_enc["user_id"])

        projects_enc["project_id_idx"] = projects_enc["project_id"].map(proj_map).astype(int)
        ratings_enc["project_id_idx"] = ratings_enc["project_id"].map(proj_map).astype(int)
        ratings_enc["user_id_idx"] = ratings_enc["user_id"].map(user_map).astype(int)

        projects_enc["distance_km"] = projects["distance_km"].values
        projects_enc["distance_score"] = projects["distance_score"].values

        # 9) similarity_score
        ur = ratings_enc[ratings_enc["user_id"] == user_id]
        most_room = ur[room_vocab].sum().idxmax() if (not ur.empty and room_vocab) else None
        most_loc = ur[loc_vocab].sum().idxmax() if (not ur.empty and loc_vocab) else None
        most_dist = ur["district"].mode().iloc[0] if (not ur.empty and "district" in ur and not ur["district"].empty) else None

        def sim_score(row):
            s = 0.0
            if most_room and row.get(most_room, 0) == 1:
                s += 1.0
            if most_loc and row.get(most_loc, 0) == 1:
                s += 1.0
            if most_dist is not None and str(row["district"]) == str(most_dist):
                s += 1.0
            return s / 3.0

        projects_enc["similarity_score"] = projects_enc.apply(sim_score, axis=1)

        # 10) tf.data
        X = {
            "user_id": ratings_enc["user_id_idx"].values.astype(np.int32),
            "project_id": ratings_enc["project_id_idx"].values.astype(np.int32),
            "room_vec": ratings_enc[room_vocab].values.astype(np.float32) if room_vocab else np.zeros((len(ratings_enc), 0), np.float32),
            "fac_vec": ratings_enc[fac_vocab].values.astype(np.float32) if fac_vocab else np.zeros((len(ratings_enc), 0), np.float32),
            "loc_vec": ratings_enc[loc_vocab].values.astype(np.float32) if loc_vocab else np.zeros((len(ratings_enc), 0), np.float32),
            "district": ratings_enc["district"].astype(str).fillna("__UNK__").values,
            "rating": ratings_enc["rating"].values.astype(np.float32),
        }

        SEED = 42
        total = len(ratings_enc)
        idx = np.arange(total)
        rng = np.random.default_rng(SEED)
        rng.shuffle(idx)

        train_size = max(1, int(0.8 * total))
        train_idx = idx[:train_size]
        test_idx = idx[train_size:]

        X_train = {k: v[train_idx] for k, v in X.items()}
        X_test = {k: v[test_idx] for k, v in X.items()} if len(test_idx) > 0 else None

        BATCH_SIZE = 256

        train_ds = (
            tf.data.Dataset.from_tensor_slices(X_train)
            .shuffle(len(train_idx), seed=SEED, reshuffle_each_iteration=True)
            .batch(BATCH_SIZE)
            .prefetch(tf.data.AUTOTUNE)
        )

        test_ds = (
            tf.data.Dataset.from_tensor_slices(X_test)
            .batch(BATCH_SIZE)
            .prefetch(tf.data.AUTOTUNE)
        ) if X_test is not None else None

        has_test = X_test is not None and len(test_idx) > 0

        district_lookup = layers.StringLookup(
            vocabulary=district_vocab,
            mask_token=None,
            num_oov_indices=1
        )

        class RankingModel(tf.keras.Model):
            def __init__(self):
                super().__init__()
                dim = 16
                reg = tf.keras.regularizers.l2(1e-5)

                self.user_emb = layers.Embedding(
                    len(user_list) + 1, dim,
                    embeddings_regularizer=reg
                )
                self.proj_emb = layers.Embedding(
                    len(proj_list) + 1, dim,
                    embeddings_regularizer=reg
                )
                self.dist_emb = layers.Embedding(
                    district_lookup.vocabulary_size(), dim,
                    embeddings_regularizer=reg
                )

                self.room_proj = layers.Dense(dim, activation="relu", kernel_regularizer=reg)
                self.fac_proj = layers.Dense(dim, activation="relu", kernel_regularizer=reg)
                self.loc_proj = layers.Dense(dim, activation="relu", kernel_regularizer=reg)

                self.bn = layers.BatchNormalization()

                self.mlp = tf.keras.Sequential([
                    layers.Dense(128, activation="relu", kernel_regularizer=reg),
                    layers.Dropout(0.15),
                    layers.Dense(64, activation="relu", kernel_regularizer=reg),
                    layers.Dropout(0.10),
                    layers.Dense(1, activation="sigmoid"),
                ])

            def call(self, f, training=False):
                u = self.user_emb(f["user_id"])
                p = self.proj_emb(f["project_id"])
                d = self.dist_emb(district_lookup(f["district"]))

                room = self.room_proj(f["room_vec"])
                fac = self.fac_proj(f["fac_vec"])
                loc = self.loc_proj(f["loc_vec"])

                z = tf.concat([u, p, d, room, fac, loc], axis=1)
                z = self.bn(z, training=training)

                out01 = self.mlp(z, training=training)
                out15 = 1.0 + 4.0 * out01
                return out15

        class CondoModel(tfrs.models.Model):
            def __init__(self):
                super().__init__()
                self.rank = RankingModel()
                self.task = tfrs.tasks.Ranking(
                    loss=tf.keras.losses.MeanSquaredError(),
                    metrics=[tf.keras.metrics.RootMeanSquaredError(name="rmse")],
                )

            def call(self, features, training=False):
                return self.rank(features, training=training)

            def compute_loss(self, features, training=False):
                features = features.copy()
                labels = features.pop("rating")
                preds = self(features, training=training)
                return self.task(labels=labels, predictions=preds)

        model = CondoModel()
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=3e-4)
        )

        monitor_metric = "val_rmse" if has_test else "rmse"
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor=monitor_metric,
                mode="min",
                patience=8,
                min_delta=1e-4,
                restore_best_weights=True,
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=monitor_metric,
                mode="min",
                factor=0.5,
                patience=3,
                min_lr=1e-5,
                verbose=1
            )
        ]

        if has_test:
            model.fit(
                train_ds,
                validation_data=test_ds,
                epochs=60,
                callbacks=callbacks,
                verbose=1
            )
            eval_ds = test_ds
            tag = "TEST"
        else:
            model.fit(
                train_ds,
                epochs=60,
                callbacks=callbacks,
                verbose=1
            )
            eval_ds = train_ds
            tag = "TRAIN"

        m = model.evaluate(eval_ds, return_dict=True, verbose=0)
        loss = float(m.get("loss")) if m.get("loss") is not None else None
        rmse = float(m.get("rmse")) if m.get("rmse") is not None else None
        
        print("\n" + "=" * 70)
        print(f"MODEL METRICS ({tag})")
        print("=" * 70)
        if loss is not None:
            print(f"LOSS                 : {loss:.4f}")
        if rmse is not None:
            print(f"RMSE                 : {rmse:.4f}")
        print("=" * 70 + "\n")

        # 11) predict
        if user_id not in user_map:
            return jsonify({"error": "userId not found in rating table"}), 400
        
        uid_idx = user_map[user_id]

        pred_input = {
            "user_id": tf.constant([uid_idx] * len(projects_enc), dtype=tf.int32),
            "project_id": tf.constant(projects_enc["project_id_idx"].values, dtype=tf.int32),
            "room_vec": tf.constant(
                projects_enc[room_vocab].values.astype(np.float32)
                if room_vocab else np.zeros((len(projects_enc), 0), np.float32)
            ),
            "fac_vec": tf.constant(
                projects_enc[fac_vocab].values.astype(np.float32)
                if fac_vocab else np.zeros((len(projects_enc), 0), np.float32)
            ),
            "loc_vec": tf.constant(
                projects_enc[loc_vocab].values.astype(np.float32)
                if loc_vocab else np.zeros((len(projects_enc), 0), np.float32)
            ),
            "district": tf.constant(projects_enc["district"].astype(str).fillna("__UNK__").values),
        }

        preds = model(pred_input).numpy().flatten()
        preds = np.clip(preds, 1.0, 5.0)
        projects_enc["predicted_score"] = preds

        projects_enc["final_score"] = (
            projects_enc["predicted_score"]
            + projects_enc["similarity_score"]
            + projects_enc["distance_score"]
        ) / 13

        # 12) filter เฉพาะตอนแสดงผล
        show_df = projects_enc
        if keep_project_ids:
            tmp = show_df[show_df["project_id"].isin(list(keep_project_ids))].copy()
            if not tmp.empty:
                show_df = tmp

        top = show_df.sort_values("final_score", ascending=False).head(top_n).copy()
        top["card_image"] = top["cover_image_path"].apply(lambda p: fix_path(p) or "/static/image/no-image.jpg")

        print_score_tables(user_id, top)

        out_cols = [
            "project_id", "project_name", "district",
            "final_score", "predicted_score", "similarity_score",
            "distance_km", "distance_score", "card_image"
        ]
        out_cols = [c for c in out_cols if c in top.columns]
        items = top[out_cols].to_dict(orient="records")

        return jsonify({
            "items": items,
            "meta": {
                "filter_mode": filter_mode,
                "radius_km": radius_km,
                "nearest_k": nearest_k,
                "ref_lat": float(ref_lat) if ref_lat is not None else None,
                "ref_lng": float(ref_lng) if ref_lng is not None else None,
                "location_source": location_source,
                "warning": warning_msg,
                "loss": loss,
                "rmse": rmse,
            }
        }), 200

    except Exception as e:
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500
    finally:
        if conn:
            conn.close()

# ------------------------------------------------------------
# Route: /api/recommend/collab_listings  |  methods: POST
# Handler: api_recommend_collab_listings
# ประเภทการตอบกลับ: API/JSON
# ------------------------------------------------------------
@app.route("/api/recommend/collab_listings", methods=["POST"])
def api_recommend_collab_listings():
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

    user_id = int(session.get("user_id"))
    data = request.get_json(silent=True) or {}

    # backend กำหนดเอง
    limit_n = MODEL_TOP_LISTINGS
    top_k = SIMILAR_TOP_K
    nearest_k = int(limit_n)
    radius_km = 10.0

    # รับจาก frontend เฉพาะพิกัดที่เลือก
    selected_lat = data.get("selected_lat")
    selected_lng = data.get("selected_lng")

    try:
        selected_lat = float(selected_lat) if selected_lat not in (None, "", "null") else None
    except:
        selected_lat = None

    try:
        selected_lng = float(selected_lng) if selected_lng not in (None, "", "null") else None
    except:
        selected_lng = None

    def _print_table(title: str, df: pd.DataFrame, max_rows: int = 20):
        try:
            pd.set_option("display.max_rows", max_rows)
            pd.set_option("display.max_columns", 200)
            pd.set_option("display.width", 240)
            pd.set_option("display.expand_frame_repr", False)
            pd.set_option("display.max_colwidth", 40)
        except:
            pass

        print("\n" + "=" * 90, flush=True)
        print(title, flush=True)
        print("=" * 90, flush=True)

        if df is None or df.empty:
            print("(no rows)\n", flush=True)
            print("=" * 90 + "\n", flush=True)
            return

        print(df.to_string(index=False), flush=True)
        print("=" * 90 + "\n", flush=True)

    def calc_age(bd):
        if not bd:
            return None
        try:
            today = date.today()
            return today.year - bd.year - ((today.month, today.day) < (bd.month, bd.day))
        except:
            return None

    def age_similarity(age_a, age_b, max_gap=10):
        if age_a is None or age_b is None:
            return 0.0

        gap = abs(age_a - age_b)

        if gap >= max_gap:
            return 0.0

        return 1.0 - (gap / max_gap)

    def income_level(s):
        if not s:
            return None
        s = str(s).strip()
        mapping = {
            "10,000-20,000": 1,
            "20,001-30,000": 2,
            "30,001-40,000": 3,
            "40,001-50,000": 4,
            "50,001-60,000": 5,
            "60,001-70,000": 6,
            "70,001-80,000": 7,
            "80,001-90,000": 8,
            "90,001-100,000": 9,
            "มากกว่า 100,000": 10,
        }
        return mapping.get(s)

    def income_similarity(lv_a, lv_b, max_gap=9):
        if lv_a is None or lv_b is None:
            return 0.0

        gap = abs(lv_a - lv_b)
        sim = 1.0 - (gap / max_gap)

        return max(0.0, sim)

    def prefer_mode_similarity(a, b):
        if not a or not b:
            return 0.0
        a = str(a).strip().lower()
        b = str(b).strip().lower()
        if a == b:
            return 1.0
        if a == "both" and b in ("rent", "buy"):
            return 0.5
        if b == "both" and a in ("rent", "buy"):
            return 0.5
        return 0.0

    def parse_int_set(csv_text):
        if not csv_text:
            return set()
        out = set()
        for x in str(csv_text).split(","):
            x = x.strip()
            if x.isdigit():
                out.add(int(x))
        return out

    def parse_text_set(csv_text):
        if not csv_text:
            return set()
        return {
            x.strip().lower()
            for x in str(csv_text).split(",")
            if x and x.strip()
        }

    def jaccard(a: set, b: set) -> float:
        if not a and not b:
            return 0.0
        inter = len(a & b)
        union = len(a | b)
        return inter / union if union else 0.0

    conn = None
    cur = None
    try:
        conn = get_db_connection()
        cur = conn.cursor(dictionary=True)

        print("\n" + "=" * 90, flush=True)
        print(f"[COLLAB] /api/recommend/collab_listings | user_id={user_id} limit={limit_n} topK={top_k} radius_km={radius_km}", flush=True)
        print("=" * 90, flush=True)

        # 1) target user
        cur.execute("""
            SELECT
                user_id, username, email,
                gender, birthday, occupation, income, prefer_mode,
                bedroom_prefer, prefer_nearby,
                home_lat, home_lng
            FROM tb_users
            WHERE user_id=%s
            LIMIT 1
        """, (user_id,))
        u = cur.fetchone()

        if not u:
            return jsonify({
                "items": [],
                "meta": {
                    "filter_mode": "none",
                    "radius_km": radius_km,
                    "nearest_k": nearest_k,
                    "warning": None
                }
            }), 200

        u_age = calc_age(u.get("birthday"))
        u_gender = u.get("gender")
        u_occ = (u.get("occupation") or "").strip().lower()
        u_income_text = u.get("income")
        u_income_lv = income_level(u_income_text)
        u_mode = (u.get("prefer_mode") or "both").strip().lower()
        u_bedroom_pref = parse_text_set(u.get("bedroom_prefer"))
        u_nearby_pref = parse_text_set(u.get("prefer_nearby"))
        u_name = u.get("username") or u.get("email") or f"USER#{user_id}"

        # ใช้หมุดก่อน ถ้าไม่มีใช้พิกัดโปรไฟล์
        ref_lat = selected_lat if selected_lat is not None else u.get("home_lat")
        ref_lng = selected_lng if selected_lng is not None else u.get("home_lng")

        print(f"target_profile: username={u_name} mode={u_mode} income={u_income_text} age={u_age}", flush=True)
        print(f"target_pref: bedroom={sorted(list(u_bedroom_pref))} nearby={sorted(list(u_nearby_pref))}", flush=True)
        print(f"ref_location: lat={ref_lat} lng={ref_lng}", flush=True)

        # allowed_types ใช้จากโปรไฟล์เท่านั้น
        if u_mode == "rent":
            allowed_types = ("rent",)
        elif u_mode == "buy":
            allowed_types = ("sale",)
        else:
            allowed_types = ("rent", "sale")

        # 2) wishlist
        cur.execute("SELECT listing_id FROM tb_wishlist WHERE user_id=%s", (user_id,))
        my_wish_listing_ids = set(
            int(r["listing_id"]) for r in (cur.fetchall() or [])
            if r.get("listing_id") is not None
        )

        cur.execute("""
            SELECT DISTINCT l.project_id
            FROM tb_wishlist w
            JOIN tb_listings l ON l.listing_id = w.listing_id
            WHERE w.user_id=%s
        """, (user_id,))
        u_wish_projects = set(
            int(r["project_id"]) for r in (cur.fetchall() or [])
            if r.get("project_id") is not None
        )

        print(f"my_wishlist_listings={len(my_wish_listing_ids)} my_wishlist_projects={len(u_wish_projects)}", flush=True)

        # 3) candidates
        cur.execute("""
            SELECT
                tu.user_id,
                COALESCE(tu.username, tu.email, CONCAT('USER#', tu.user_id)) AS display_name,
                tu.gender, tu.birthday, tu.occupation, tu.income, tu.prefer_mode,
                tu.bedroom_prefer, tu.prefer_nearby,
                GROUP_CONCAT(DISTINCT l.project_id) AS wish_projects_csv
            FROM tb_users tu
            LEFT JOIN tb_wishlist w ON w.user_id = tu.user_id
            LEFT JOIN tb_listings  l ON l.listing_id = w.listing_id
            WHERE tu.user_id <> %s AND tu.role='user'
            GROUP BY
                tu.user_id, display_name,
                tu.gender, tu.birthday, tu.occupation, tu.income, tu.prefer_mode,
                tu.bedroom_prefer, tu.prefer_nearby
        """, (user_id,))
        cands = cur.fetchall() or []
        print(f"candidate_users={len(cands)}", flush=True)

        # 4) similarity
        sims = []
        for c in cands:
            c_uid = int(c["user_id"])
            c_name = c.get("display_name") or f"USER#{c_uid}"

            c_age = calc_age(c.get("birthday"))
            c_gender = c.get("gender")
            c_occ = (c.get("occupation") or "").strip().lower()
            c_income_lv = income_level(c.get("income"))
            c_mode = (c.get("prefer_mode") or "").strip().lower()
            c_wish_projects = parse_int_set(c.get("wish_projects_csv"))
            c_bedroom_pref = parse_text_set(c.get("bedroom_prefer"))
            c_nearby_pref = parse_text_set(c.get("prefer_nearby"))

            age_sim = age_similarity(u_age, c_age)
            gender_sim = 1.0 if (u_gender and c_gender and u_gender == c_gender) else 0.0
            occ_sim = 1.0 if (u_occ and c_occ and u_occ == c_occ) else 0.0
            inc_sim = income_similarity(u_income_lv, c_income_lv)
            mode_sim = prefer_mode_similarity(u_mode, c_mode)
            wish_sim = jaccard(u_wish_projects, c_wish_projects)
            bedroom_sim = jaccard(u_bedroom_pref, c_bedroom_pref)
            nearby_sim = jaccard(u_nearby_pref, c_nearby_pref)

            total = (
                age_sim +
                gender_sim +
                occ_sim +
                inc_sim +
                mode_sim +
                wish_sim +
                bedroom_sim +
                nearby_sim
            ) / 8

            sims.append({
                "user_id": c_uid,
                "name": c_name,
                "score": float(total),
                "age_sim": float(age_sim),
                "gender_sim": float(gender_sim),
                "occ_sim": float(occ_sim),
                "inc_sim": float(inc_sim),
                "mode_sim": float(mode_sim),
                "wish_sim": float(wish_sim),
                "bedroom_sim": float(bedroom_sim),
                "nearby_sim": float(nearby_sim),
            })

        sims.sort(key=lambda x: x["score"], reverse=True)
        top_sims = sims[:top_k]

        df_sim = pd.DataFrame(top_sims)
        if not df_sim.empty:
            cols = [
                "user_id", "name", "score",
                "wish_sim", "bedroom_sim", "nearby_sim",
                "inc_sim", "mode_sim", "age_sim", "gender_sim", "occ_sim"
            ]
            cols = [c for c in cols if c in df_sim.columns]
            df_sim = df_sim[cols].copy()
            for c in ["score", "wish_sim", "bedroom_sim", "nearby_sim", "inc_sim", "mode_sim", "age_sim", "gender_sim", "occ_sim"]:
                if c in df_sim.columns:
                    df_sim[c] = pd.to_numeric(df_sim[c], errors="coerce").round(4)
            if "name" in df_sim.columns:
                df_sim["name"] = df_sim["name"].astype(str).str.slice(0, 20)
        _print_table("[TOP SIMILAR USERS]", df_sim, max_rows=top_k)

        top_users = [s["user_id"] for s in top_sims if s["score"] > 0]
        print(f"selected_top_users={top_users}", flush=True)

        rows = []
        used_mode = "main"

        # ดึงเผื่อไว้ก่อน เพื่อให้พอหลังกรองระยะ
        fetch_limit = max(int(limit_n) * 8, 200)

        # 5) main
        if top_users:
            top_ph = ",".join(["%s"] * len(top_users))
            type_ph = ",".join(["%s"] * len(allowed_types))

            exclude_sql = ""
            exclude_params = []
            if my_wish_listing_ids:
                ex_ph = ",".join(["%s"] * len(my_wish_listing_ids))
                exclude_sql = f" AND l.listing_id NOT IN ({ex_ph}) "
                exclude_params = list(my_wish_listing_ids)

            params_main = (
                [user_id] +
                top_users +
                list(allowed_types) +
                [user_id] +
                exclude_params +
                [fetch_limit]
            )

            cur.execute(f"""
                SELECT
                    l.listing_id, l.project_id, l.owner_user_id,
                    COALESCE(ou.username, ou.email, CONCAT('USER#', ou.user_id)) AS owner_name,

                    l.listing_type, l.room_type, l.size_sqm, l.price, l.bedrooms, l.bathroom,
                    l.created_at,

                    p.name AS project_name, p.district, p.cover_image_path, p.p_lat, p.p_lng,

                    (
                      SELECT li.image_path
                      FROM tb_listing_images li
                      WHERE li.listing_id = l.listing_id
                      ORDER BY li.sort_order ASC, li.image_id ASC
                      LIMIT 1
                    ) AS listing_cover,

                    COUNT(DISTINCT w.user_id) AS liked_by_similar_users,
                    CASE WHEN w2.wishlist_id IS NULL THEN 0 ELSE 1 END AS is_saved

                FROM tb_wishlist w
                JOIN tb_listings l ON l.listing_id = w.listing_id
                JOIN tb_projects p ON p.project_id = l.project_id
                LEFT JOIN tb_users ou ON ou.user_id = l.owner_user_id
                LEFT JOIN tb_wishlist w2
                       ON w2.listing_id = l.listing_id
                      AND w2.user_id = %s

                WHERE w.user_id IN ({top_ph})
                  AND l.approval_status='approved'
                  AND l.listing_type IN ({type_ph})
                  AND l.owner_user_id <> %s
                  {exclude_sql}

                GROUP BY
                  l.listing_id, l.project_id, l.owner_user_id, owner_name,
                  l.listing_type, l.room_type, l.size_sqm, l.price, l.bedrooms, l.bathroom,
                  l.created_at,
                  p.name, p.district, p.cover_image_path, p.p_lat, p.p_lng,
                  listing_cover,
                  w2.wishlist_id

                ORDER BY liked_by_similar_users DESC, l.created_at DESC
                LIMIT %s
            """, params_main)

            rows = cur.fetchall() or []

        # 6) fallback
        if not rows:
            used_mode = "fallback"
            type_ph2 = ",".join(["%s"] * len(allowed_types))

            exclude_sql2 = ""
            exclude_params2 = []
            if my_wish_listing_ids:
                ex_ph2 = ",".join(["%s"] * len(my_wish_listing_ids))
                exclude_sql2 = f" AND l.listing_id NOT IN ({ex_ph2}) "
                exclude_params2 = list(my_wish_listing_ids)

            params_fb = (
                [user_id] +
                list(allowed_types) +
                [user_id] +
                exclude_params2 +
                [fetch_limit]
            )

            cur.execute(f"""
                SELECT
                    l.listing_id, l.project_id, l.owner_user_id,
                    COALESCE(ou.username, ou.email, CONCAT('USER#', ou.user_id)) AS owner_name,

                    l.listing_type, l.room_type, l.size_sqm, l.price, l.bedrooms, l.bathroom,
                    l.created_at,

                    p.name AS project_name, p.district, p.cover_image_path, p.p_lat, p.p_lng,

                    (
                      SELECT li.image_path
                      FROM tb_listing_images li
                      WHERE li.listing_id = l.listing_id
                      ORDER BY li.sort_order ASC, li.image_id ASC
                      LIMIT 1
                    ) AS listing_cover,

                    CASE WHEN w2.wishlist_id IS NULL THEN 0 ELSE 1 END AS is_saved

                FROM tb_listings l
                JOIN tb_projects p ON p.project_id = l.project_id
                LEFT JOIN tb_users ou ON ou.user_id = l.owner_user_id
                LEFT JOIN tb_wishlist w2
                       ON w2.listing_id = l.listing_id
                      AND w2.user_id = %s

                WHERE l.approval_status='approved'
                  AND l.listing_type IN ({type_ph2})
                  AND l.owner_user_id <> %s
                  {exclude_sql2}
                ORDER BY l.created_at DESC
                LIMIT %s
            """, params_fb)

            rows = cur.fetchall() or []

        # ทำความสะอาด + คำนวณระยะ
        rows = normalize_rows(rows)
        fallback_img = "/static/image/no-image.jpg"

        for x in rows:
            img = fix_path(x.get("listing_cover")) or fix_path(x.get("cover_image_path")) or fallback_img
            x["card_image"] = img
            try:
                x["is_saved"] = 1 if int(x.get("is_saved") or 0) == 1 else 0
            except:
                x["is_saved"] = 0
            if not x.get("owner_name"):
                x["owner_name"] = "-"

            try:
                if ref_lat is not None and ref_lng is not None and x.get("p_lat") is not None and x.get("p_lng") is not None:
                    x["distance_km"] = round(
                        haversine_km(float(ref_lat), float(ref_lng), float(x["p_lat"]), float(x["p_lng"])),
                        2
                    )
                else:
                    x["distance_km"] = None
            except:
                x["distance_km"] = None

        # กรองในรัศมี
        filter_mode = "none"
        warning_msg = None
        final_rows = rows

        if ref_lat is not None and ref_lng is not None:
            with_dist = [r for r in rows if r.get("distance_km") is not None]

            in_radius = [r for r in with_dist if float(r["distance_km"]) <= float(radius_km)]
            if in_radius:
                final_rows = in_radius[:limit_n]
                filter_mode = f"radius_{int(radius_km)}km"
            else:
                nearest = sorted(with_dist, key=lambda r: r["distance_km"])[:max(1, min(nearest_k, len(with_dist)))]
                final_rows = nearest[:limit_n] if nearest else rows[:limit_n]
                filter_mode = f"nearest_{nearest_k}"
                warning_msg = "ไม่พบประกาศในพิกัดที่เลือก จึงแสดงที่ใกล้ที่สุด"

        # debug ตารางผลลัพธ์
        df_res = pd.DataFrame(final_rows)
        if not df_res.empty:
            cols = [
                "listing_id", "project_name", "listing_type", "price",
                "bedrooms", "bathroom", "size_sqm",
                "owner_name", "liked_by_similar_users", "distance_km"
            ]
            cols = [c for c in cols if c in df_res.columns]
            df_res = df_res[cols].copy()

            if "price" in df_res.columns:
                df_res["price"] = pd.to_numeric(df_res["price"], errors="coerce").fillna(0).astype(int)
            if "size_sqm" in df_res.columns:
                df_res["size_sqm"] = pd.to_numeric(df_res["size_sqm"], errors="coerce").round(1)

            if "project_name" in df_res.columns:
                df_res["project_name"] = df_res["project_name"].astype(str).str.slice(0, 28)
            if "owner_name" in df_res.columns:
                df_res["owner_name"] = df_res["owner_name"].astype(str).str.slice(0, 18)

        _print_table(
            f"[RESULT LISTINGS] used_mode={used_mode} filter_mode={filter_mode} rows={len(final_rows)} warning={warning_msg}",
            df_res,
            max_rows=limit_n
        )

        print("=" * 90 + "\n", flush=True)

        return jsonify({
            "items": final_rows,
            "meta": {
                "filter_mode": filter_mode,
                "radius_km": radius_km,
                "nearest_k": nearest_k,
                "warning": warning_msg
            }
        }), 200

    except Exception as e:
        return jsonify({"error": str(e), "traceback": traceback.format_exc()}), 500
    finally:
        try:
            if cur:
                cur.close()
        except:
            pass
        try:
            if conn:
                conn.close()
        except:
            pass

# ============================================================
# ROUTES: PROJECT REQUESTS
# ============================================================

# ------------------------------------------------------------
# Route: /project/request/new  |  methods: GET
# Handler: project_request_form
# หน้า/เทมเพลตที่เกี่ยวข้อง: templates/project_request_form.html
# ประเภทการตอบกลับ: PAGE/HTML
# ------------------------------------------------------------
@app.route("/project/request/new", methods=["GET"])
def project_request_form():
    if "user_id" not in session:
        flash("กรุณาเข้าสู่ระบบก่อน", "warning")
        return redirect(url_for("login"))
    
# form ว่าง ๆ แบบนี้คือการ เตรียมค่า default ให้ template ใช้งานได้
    form = {
        "name": "",
        "district": "",
        "room_type": "",
        "facilities": "",
        "location": "",
        "common_sqm": "",
        "p_lat": "",
        "p_lng": "",
    }
    errors = {}

    return render_template("project_request_form.html", form=form, errors=errors)


# ------------------------------------------------------------
# Route: /api/project-request/check-name  |  methods: GET
# Handler: api_project_request_check_name
# ประเภทการตอบกลับ: API/JSON
# ------------------------------------------------------------
@app.route("/api/project-request/check-name", methods=["GET"])
def api_project_request_check_name():
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

    name = (request.args.get("name") or "").strip()
    if not name:
        return jsonify({
            "taken": False,
            "exists_project": False,
            "exists_request": False,
            "message": ""
        })

    conn = get_db_connection()
    cur = conn.cursor()

    try:
        cur.execute("""
            SELECT 1
            FROM tb_projects
            WHERE LOWER(TRIM(name)) = LOWER(TRIM(%s))
            LIMIT 1
        """, (name,))
        exists_project = cur.fetchone() is not None

        cur.execute("""
            SELECT 1
            FROM tb_project_requests
            WHERE LOWER(TRIM(name)) = LOWER(TRIM(%s))
              AND status = 'pending'
            LIMIT 1
        """, (name,))
        exists_request = cur.fetchone() is not None

        message = ""
        if exists_project:
            message = "โครงการนี้อยู่ในระบบแล้ว"
        elif exists_request:
            message = "มีคำขอเสนอโครงการนี้รอการตรวจสอบอยู่แล้ว"

        return jsonify({
            "taken": (exists_project or exists_request),
            "exists_project": exists_project,
            "exists_request": exists_request,
            "message": message
        })
    finally:
        cur.close()
        conn.close()

# ------------------------------------------------------------
# Route: /project/request/create  |  methods: POST
# Handler: project_request_create
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/project/request/create", methods=["POST"])
def project_request_create():
    r = login_required()
    if r is not True:
        return r

    ensure_upload_dirs()
    user_id = session["user_id"]

    name = (request.form.get("name") or "").strip()
    district = (request.form.get("district") or "").strip()
    room_type = (request.form.get("room_type") or "").strip()
    facilities = (request.form.get("facilities") or "").strip()
    location = (request.form.get("location") or "").strip()
    common_sqm = (request.form.get("common_sqm") or "").strip()
    p_lat = (request.form.get("p_lat") or "").strip()
    p_lng = (request.form.get("p_lng") or "").strip()

    cover_image = request.files.get("cover_image")
    other_docs = request.files.getlist("other_docs")

    form = {
        "name": name,
        "district": district,
        "room_type": room_type,
        "facilities": facilities,
        "location": location,
        "common_sqm": common_sqm,
        "p_lat": p_lat,
        "p_lng": p_lng,
    }
    errors = {}

    # validate ช่องบังคับ
    if not name:
        errors["name"] = "กรุณากรอกชื่อโครงการ"
    if not district:
        errors["district"] = "กรุณากรอกเขต"

    if errors:
        return render_template("project_request_form.html", errors=errors, form=form), 400

    def to_float_or_none(v):
        if v is None:
            return None
        s = str(v).strip()
        if s == "":
            return None
        try:
            return float(s)
        except:
            return None

    common_sqm_val = to_float_or_none(common_sqm)
    p_lat_val = to_float_or_none(p_lat)
    p_lng_val = to_float_or_none(p_lng)

    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)

    try:
        # เช็กว่าโครงการนี้มีอยู่จริงแล้วหรือยัง
        cur.execute("""
            SELECT project_id
            FROM tb_projects
            WHERE LOWER(TRIM(name)) = LOWER(TRIM(%s))
            LIMIT 1
        """, (name,))
        exists_project = cur.fetchone()
        if exists_project:
            errors["name"] = "โครงการนี้อยู่ในระบบแล้ว"
            return render_template("project_request_form.html", errors=errors, form=form), 409

        # เช็กว่ามีคำขอ pending ชื่อเดียวกันอยู่หรือยัง
        cur.execute("""
            SELECT request_id
            FROM tb_project_requests
            WHERE LOWER(TRIM(name)) = LOWER(TRIM(%s))
              AND status = 'pending'
            LIMIT 1
        """, (name,))
        exists_request = cur.fetchone()
        if exists_request:
            errors["name"] = "มีคำขอเสนอโครงการนี้รอการตรวจสอบอยู่แล้ว"
            return render_template("project_request_form.html", errors=errors, form=form), 409

        # save รูปปกโครงการ 1 รูป
        cover_image_path = save_file_uuid(
            cover_image,
            PROJECT_REQUESTS_DIR,
            ALLOWED_IMAGE_EXT,
            prefix="project_req"
        )

        cur2 = conn.cursor()

        # insert ตารางคำขอหลัก
        cur2.execute("""
            INSERT INTO tb_project_requests
            (user_id, name, district, room_type, facilities, location,
             common_sqm, p_lat, p_lng, cover_image_path, status, created_at)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending', NOW())
        """, (
            user_id,
            name,
            district,
            room_type if room_type else None,
            facilities if facilities else None,
            location if location else None,
            common_sqm_val,
            p_lat_val,
            p_lng_val,
            cover_image_path
        ))

        request_id = cur2.lastrowid

        # save หลักฐานประกอบหลายไฟล์
        doc_paths = save_files_uuid(
            other_docs,
            PROJECT_REQUEST_DOCS_DIR,
            ALLOWED_DOC_EXT,
            prefix="project_doc"
        )

        for dp in doc_paths:
            cur2.execute("""
                INSERT INTO tb_project_request_docs (request_id, doc_path)
                VALUES (%s, %s)
            """, (request_id, dp))

        conn.commit()
        cur2.close()

        flash("ส่งคำขอเสนอโครงการเรียบร้อยแล้ว รอแอดมินตรวจสอบ", "success")
        return redirect(url_for("listing_new"))

    except mysql.connector.Error as err:
        conn.rollback()
        errors["general"] = f"ส่งคำขอไม่สำเร็จ: {err}"
        return render_template("project_request_form.html", errors=errors, form=form), 500

    finally:
        cur.close()
        conn.close()

# ------------------------------------------------------------
# Route: /project/request/<int:request_id>/cancel  |  methods: POST
# Handler: user_cancel_project_request
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/project/request/<int:request_id>/cancel", methods=["POST"])
def user_cancel_project_request(request_id):
    r = login_required()
    if r is not True:
        return r

    user_id = session["user_id"]
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)

    try:
        cur.execute("""
            SELECT request_id, status
            FROM tb_project_requests
            WHERE request_id=%s AND user_id=%s
            LIMIT 1
        """, (request_id, user_id))
        row = cur.fetchone()

        if not row:
            flash("ไม่พบคำขอนี้", "danger")
            return redirect(url_for("my_listings"))

        if str(row.get("status") or "").lower() != "pending":
            flash("ยกเลิกได้เฉพาะคำขอที่ pending", "warning")
            return redirect(url_for("my_listings"))

        cur2 = conn.cursor()
        cur2.execute("DELETE FROM tb_project_requests WHERE request_id=%s AND user_id=%s", (request_id, user_id))
        conn.commit()
        cur2.close()

        flash("ยกเลิกคำขอเรียบร้อยแล้ว", "success")
        return redirect(url_for("my_listings"))

    except mysql.connector.Error as err:
        conn.rollback()
        flash(f"ยกเลิกคำขอไม่สำเร็จ: {err}", "danger")
        return redirect(url_for("my_listings"))
    finally:
        cur.close()
        conn.close()

# ------------------------------------------------------------
# Route: /project/request/<int:request_id>/delete  |  methods: POST
# Handler: user_delete_project_request
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/project/request/<int:request_id>/delete", methods=["POST"])
def user_delete_project_request(request_id):
    r = login_required()
    if r is not True:
        return r

    user_id = session["user_id"]
    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)

    try:
        cur.execute("""
            SELECT request_id, status
            FROM tb_project_requests
            WHERE request_id=%s AND user_id=%s
            LIMIT 1
        """, (request_id, user_id))
        row = cur.fetchone()

        if not row:
            flash("ไม่พบคำขอนี้", "danger")
            return redirect(url_for("my_listings"))

        if str(row.get("status") or "").lower() != "rejected":
            flash("ลบได้เฉพาะคำขอที่ rejected", "warning")
            return redirect(url_for("my_listings"))

        cur2 = conn.cursor()
        cur2.execute("DELETE FROM tb_project_requests WHERE request_id=%s AND user_id=%s", (request_id, user_id))
        conn.commit()
        cur2.close()

        flash("ลบคำขอเรียบร้อยแล้ว", "success")
        return redirect(url_for("my_listings"))

    except mysql.connector.Error as err:
        conn.rollback()
        flash(f"ลบคำขอไม่สำเร็จ: {err}", "danger")
        return redirect(url_for("my_listings"))
    finally:
        cur.close()
        conn.close()

# ============================================================
# ROUTES: PROFILE
# ============================================================

# ------------------------------------------------------------
# Route: /profile  |  methods: GET, POST
# Handler: profile
# หน้า/เทมเพลตที่เกี่ยวข้อง: templates/profile.html
# ประเภทการตอบกลับ: PAGE/HTML
# ------------------------------------------------------------
@app.route("/profile", methods=["GET", "POST"])
def profile():
    r = login_required()
    if r is not True:
        return r

    user_id = session["user_id"]

    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        gender = (request.form.get("gender") or "").strip()
        birthday = (request.form.get("birthday") or "").strip()
        occupation = (request.form.get("occupation") or "").strip()
        income = (request.form.get("income") or "").strip()
        prefer_mode = (request.form.get("prefer_mode") or "").strip()

        bedroom_prefer = ",".join(request.form.getlist("bedroom_prefer"))
        prefer_nearby = ",".join(request.form.getlist("prefer_nearby"))

        home_lat = (request.form.get("home_lat") or "").strip()
        home_lng = (request.form.get("home_lng") or "").strip()

        if gender in ["ชาย", "M", "m"]:
            gender = "M"
        elif gender in ["หญิง", "F", "f"]:
            gender = "F"
        else:
            gender = None

        if not username:
            flash("กรุณากรอก username", "danger")
            return redirect(url_for("profile"))

        # ===== validate birthday =====
        if not birthday:
            flash("กรุณาเลือกวันเกิด", "danger")
            return redirect(url_for("profile"))

        try:
            birth_obj = datetime.strptime(birthday, "%Y-%m-%d").date()
        except ValueError:
            flash("รูปแบบวันเกิดไม่ถูกต้อง", "danger")
            return redirect(url_for("profile"))

        today = date.today()
        age = today.year - birth_obj.year - (
            (today.month, today.day) < (birth_obj.month, birth_obj.day)
        )

        if age < 18:
            flash("อายุต้องไม่น้อยกว่า 18 ปี", "danger")
            return redirect(url_for("profile"))

        birthday_value = birth_obj
        occupation_value = occupation if occupation else None
        income_value = income if income else None
        prefer_mode_value = prefer_mode if prefer_mode else None
        bedroom_prefer_value = bedroom_prefer if bedroom_prefer else None
        prefer_nearby_value = prefer_nearby if prefer_nearby else None

        try:
            home_lat_value = float(home_lat) if home_lat else None
        except:
            flash("ละติจูดต้องเป็นตัวเลข", "danger")
            return redirect(url_for("profile"))

        try:
            home_lng_value = float(home_lng) if home_lng else None
        except:
            flash("ลองจิจูดต้องเป็นตัวเลข", "danger")
            return redirect(url_for("profile"))

        conn = get_db_connection()
        cursor = conn.cursor(dictionary=True)

        try:
            cursor.execute("""
                SELECT user_id
                FROM tb_users
                WHERE username=%s AND user_id<>%s
                LIMIT 1
            """, (username, user_id))
            dup = cursor.fetchone()

            if dup:
                flash("ชื่อผู้ใช้นี้ถูกใช้งานแล้ว", "danger")
                return redirect(url_for("profile"))

            cur2 = conn.cursor()
            cur2.execute("""
                UPDATE tb_users
                SET username=%s,
                    gender=%s,
                    birthday=%s,
                    occupation=%s,
                    income=%s,
                    prefer_mode=%s,
                    bedroom_prefer=%s,
                    prefer_nearby=%s,
                    home_lat=%s,
                    home_lng=%s
                WHERE user_id=%s
            """, (
                username,
                gender,
                birthday_value,
                occupation_value,
                income_value,
                prefer_mode_value,
                bedroom_prefer_value,
                prefer_nearby_value,
                home_lat_value,
                home_lng_value,
                user_id
            ))
            conn.commit()
            cur2.close()

            session["user_name"] = username
            flash("อัปเดตข้อมูลโปรไฟล์เรียบร้อยแล้ว", "success")
            return redirect(url_for("profile"))

        except mysql.connector.Error as err:
            conn.rollback()
            if getattr(err, "errno", None) == 1062:
                msg = str(err)
                if "tb_users.username" in msg or "username" in msg:
                    flash("ชื่อผู้ใช้นี้ถูกใช้งานแล้ว", "danger")
                else:
                    flash("บันทึกข้อมูลไม่สำเร็จ", "danger")
            else:
                flash("บันทึกข้อมูลไม่สำเร็จ", "danger")
            return redirect(url_for("profile"))

        finally:
            cursor.close()
            conn.close()

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT user_id, username, email, gender, birthday, occupation, income,
               prefer_mode, bedroom_prefer, prefer_nearby, home_lat, home_lng
        FROM tb_users
        WHERE user_id=%s
        LIMIT 1
    """, (user_id,))
    user = cursor.fetchone()
    cursor.close()
    conn.close()

    if not user:
        flash("ไม่พบข้อมูลผู้ใช้", "danger")
        return redirect(url_for("home"))

    user = {k: normalize_value(v) for k, v in user.items()}
    user["bedroom_prefer_list"] = to_list(user.get("bedroom_prefer"))
    user["prefer_nearby_list"] = to_list(user.get("prefer_nearby"))

    return render_template("profile.html", user=user)


# เช็ค username ซ้ำ
@app.route("/api/profile/check")
def api_profile_check():
    r = login_required()
    if r is not True:
        return jsonify({"error": "unauthorized"}), 401

    user_id = int(session.get("user_id"))
    username = (request.args.get("username", "") or "").strip()

    username_taken = False
    if username:
        conn = get_db_connection()
        cur = conn.cursor()
        cur.execute(
            "SELECT 1 FROM tb_users WHERE username=%s AND user_id<>%s LIMIT 1",
            (username, user_id)
        )
        username_taken = cur.fetchone() is not None
        cur.close()
        conn.close()

    return jsonify({"username_taken": username_taken})


# ============================================================
# ROUTES: ADMIN (Dashboard & Moderation)
# ============================================================

# ------------------------------------------------------------
# Route: /admin/dashboard  |  methods: GET
# Handler: admin_dashboard
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/admin/dashboard")
def admin_dashboard():
    r = admin_required()
    if r is not True:
        return r

    # =========================
    #  Pagination: Pending
    # =========================
    p_page = int(request.args.get("p_page", 1))
    p_per_page = int(request.args.get("p_per_page", 50))
    if p_page < 1:
        p_page = 1
    if p_per_page < 10:
        p_per_page = 10
    if p_per_page > 200:
        p_per_page = 200
    p_offset = (p_page - 1) * p_per_page

    # =========================
    #  Pagination: Recent
    # =========================
    page = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 50))
    if page < 1:
        page = 1
    if per_page < 10:
        per_page = 10
    if per_page > 200:
        per_page = 200
    offset = (page - 1) * per_page

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    # ---------- Pending: count ----------
    cursor.execute("""
        SELECT COUNT(*) AS c
        FROM tb_listings
        WHERE approval_status='pending'
    """)
    total_pending = cursor.fetchone()["c"]

    # ---------- Pending: page rows ----------
    cursor.execute("""
        SELECT l.listing_id, l.project_id, p.name AS project_name,
               l.owner_user_id, u.username AS owner_name,
               l.listing_type, l.room_type, l.size_sqm, l.price,
               l.approval_status, l.created_at
        FROM tb_listings l
        JOIN tb_projects p ON p.project_id = l.project_id
        JOIN tb_users u ON u.user_id = l.owner_user_id
        WHERE l.approval_status='pending'
        ORDER BY l.created_at DESC, l.listing_id DESC
        LIMIT %s OFFSET %s
    """, (p_per_page, p_offset))
    pending = cursor.fetchall()

    # ---------- Recent: count ----------
    cursor.execute("""
        SELECT COUNT(*) AS c
        FROM tb_listings
        WHERE approval_status IN ('approved','rejected')
    """)
    total_recent = cursor.fetchone()["c"]

    # ---------- Recent: page rows ----------
    cursor.execute("""
        SELECT l.listing_id, l.project_id, p.name AS project_name,
               l.owner_user_id, u.username AS owner_name,
               l.listing_type, l.room_type, l.price, l.approval_status, l.created_at
        FROM tb_listings l
        JOIN tb_projects p ON p.project_id = l.project_id
        JOIN tb_users u ON u.user_id = l.owner_user_id
        WHERE l.approval_status IN ('approved','rejected')
        ORDER BY l.created_at DESC, l.listing_id DESC
        LIMIT %s OFFSET %s
    """, (per_page, offset))
    recent = cursor.fetchall()

    cursor.close()
    conn.close()

    total_pending_pages = (total_pending + p_per_page - 1) // p_per_page
    total_pages = (total_recent + per_page - 1) // per_page

    return render_template(
        "admin_dashboard.html",
        pending=normalize_rows(pending),
        recent=normalize_rows(recent),

        # pending pager
        p_page=p_page,
        p_per_page=p_per_page,
        total_pending_pages=total_pending_pages,
        total_pending=total_pending,

        # recent pager
        page=page,
        per_page=per_page,
        total_pages=total_pages,
        total_recent=total_recent
    )

# ------------------------------------------------------------
# Route: /admin/listings/<int:listing_id>  |  methods: GET
# Handler: admin_listing_detail
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/admin/listings/<int:listing_id>")
def admin_listing_detail(listing_id):
    r = admin_required()
    if r is not True:
        return r

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT l.*, p.name AS project_name, p.district, p.location, p.common_sqm, p.room_type AS project_room_type,
               p.p_lat, p.p_lng, u.username AS owner_name
        FROM tb_listings l
        JOIN tb_projects p ON p.project_id = l.project_id
        JOIN tb_users u ON u.user_id = l.owner_user_id
        WHERE l.listing_id=%s
        LIMIT 1
    """, (listing_id,))
    listing = cursor.fetchone()

    if not listing:
        cursor.close()
        conn.close()
        flash("ไม่พบประกาศ", "danger")
        return redirect(url_for("admin_dashboard"))

    cursor.execute("""
        SELECT image_id, image_path, sort_order, created_at
        FROM tb_listing_images
        WHERE listing_id=%s
        ORDER BY sort_order ASC, image_id ASC
    """, (listing_id,))
    images = cursor.fetchall()

    cursor.execute("""
        SELECT doc_id, doc_type, file_path, note, created_at
        FROM tb_listing_documents
        WHERE listing_id=%s
        ORDER BY doc_id ASC
    """, (listing_id,))
    docs = cursor.fetchall()

    cursor.close()
    conn.close()

    listing = {k: normalize_value(v) for k, v in listing.items()}
    listing["project_room_type_list"] = to_list(listing.get("project_room_type"))
    listing["project_location_list"] = to_list(listing.get("location"))

    return render_template(
        "admin_listing_detail.html",
        listing=listing,
        images=normalize_rows(images),
        docs=normalize_rows(docs)
    )

# ------------------------------------------------------------
# Route: /admin/listings/<int:listing_id>/approve  |  methods: POST
# Handler: admin_approve_listing
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/admin/listings/<int:listing_id>/approve", methods=["POST"])
def admin_approve_listing(listing_id):
    r = admin_required()
    if r is not True:
        return r

    admin_id = session["user_id"]
    conn = get_db_connection()
    cur = conn.cursor()

    try:
        cur.execute("""
            UPDATE tb_listings
            SET approval_status='approved', approved_by=%s, reject_reason=NULL
            WHERE listing_id=%s
        """, (admin_id, listing_id))
        conn.commit()
        flash("อนุมัติประกาศแล้ว ✅", "success")
    except mysql.connector.Error as err:
        conn.rollback()
        flash(f"อนุมัติไม่สำเร็จ: {err}", "danger")
    finally:
        cur.close()
        conn.close()

    return redirect(url_for("admin_listing_detail", listing_id=listing_id))

# ------------------------------------------------------------
# Route: /admin/listings/<int:listing_id>/reject  |  methods: POST
# Handler: admin_reject_listing
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/admin/listings/<int:listing_id>/reject", methods=["POST"])
def admin_reject_listing(listing_id):
    r = admin_required()
    if r is not True:
        return r

    admin_id = session["user_id"]
    reason = request.form.get("reject_reason", "").strip() or None

    conn = get_db_connection()
    cur = conn.cursor()
    try:
        cur.execute("""
            UPDATE tb_listings
            SET approval_status='rejected', approved_by=%s, reject_reason=%s
            WHERE listing_id=%s
        """, (admin_id, reason, listing_id))
        conn.commit()
        flash("ปฏิเสธประกาศแล้ว", "success")
    except mysql.connector.Error as err:
        conn.rollback()
        flash(f"ปฏิเสธไม่สำเร็จ: {err}", "danger")
    finally:
        cur.close()
        conn.close()

    return redirect(url_for("admin_listing_detail", listing_id=listing_id))

# ============================================================
# Rating API (Private)

# ============================================================

# ------------------------------------------------------------
# Route: /admin/project_requests  |  methods: GET
# Handler: admin_project_requests
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/admin/project_requests")
def admin_project_requests():
    r = admin_required()
    if r is not True:
        return r

    # Pagination: Pending
    try:
        p_page = int(request.args.get("p_page", 1))
    except:
        p_page = 1

    try:
        p_per_page = int(request.args.get("p_per_page", 50))
    except:
        p_per_page = 50

    if p_page < 1:
        p_page = 1
    if p_per_page < 10:
        p_per_page = 10
    if p_per_page > 200:
        p_per_page = 200

    p_offset = (p_page - 1) * p_per_page

    # Pagination: Recent
    try:
        page = int(request.args.get("page", 1))
    except:
        page = 1

    try:
        per_page = int(request.args.get("per_page", 50))
    except:
        per_page = 50

    if page < 1:
        page = 1
    if per_page < 10:
        per_page = 10
    if per_page > 200:
        per_page = 200

    offset = (page - 1) * per_page

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    # ---------- Pending: count ----------
    cursor.execute("""
        SELECT COUNT(*) AS c
        FROM tb_project_requests
        WHERE status='pending'
    """)
    total_pending = int((cursor.fetchone() or {}).get("c") or 0)

    # ---------- Pending: page rows ----------
    cursor.execute("""
        SELECT
            r.request_id,
            r.user_id,
            r.name,
            r.district,
            r.room_type,
            r.cover_image_path,
            r.status,
            r.created_at,
            u.username
        FROM tb_project_requests r
        LEFT JOIN tb_users u ON u.user_id = r.user_id
        WHERE r.status='pending'
        ORDER BY r.created_at DESC
        LIMIT %s OFFSET %s
    """, (p_per_page, p_offset))
    pending_requests = cursor.fetchall() or []

    # ---------- Recent: count ----------
    cursor.execute("""
        SELECT COUNT(*) AS c
        FROM tb_project_requests r
        WHERE
            r.status = 'rejected'
            OR (
                r.status = 'approved'
                AND EXISTS (
                    SELECT 1
                    FROM tb_projects p
                    WHERE LOWER(p.name) = LOWER(r.name)
                )
            )
    """)
    total_recent = int((cursor.fetchone() or {}).get("c") or 0)

    # ---------- Recent: page rows ----------
    cursor.execute("""
        SELECT
            r.request_id,
            r.user_id,
            r.name,
            r.district,
            r.room_type,
            r.cover_image_path,
            r.status,
            r.created_at,
            u.username
        FROM tb_project_requests r
        LEFT JOIN tb_users u ON u.user_id = r.user_id
        WHERE
            r.status = 'rejected'
            OR (
                r.status = 'approved'
                AND EXISTS (
                    SELECT 1
                    FROM tb_projects p
                    WHERE LOWER(p.name) = LOWER(r.name)
                )
            )
        ORDER BY r.created_at DESC
        LIMIT %s OFFSET %s
    """, (per_page, offset))
    recent_requests = cursor.fetchall() or []

    cursor.close()
    conn.close()

    total_pending_pages = (total_pending + p_per_page - 1) // p_per_page if total_pending > 0 else 1
    total_pages = (total_recent + per_page - 1) // per_page if total_recent > 0 else 1

    return render_template(
        "admin_project_requests.html",
        pending_requests=normalize_rows(pending_requests),
        recent_requests=normalize_rows(recent_requests),

        p_page=p_page,
        p_per_page=p_per_page,
        total_pending_pages=total_pending_pages,
        total_pending=total_pending,

        page=page,
        per_page=per_page,
        total_pages=total_pages,
        total_recent=total_recent
    )

# ------------------------------------------------------------
# Route: /admin/project_requests/<int:request_id>  |  methods: GET
# Handler: admin_project_request_detail
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/admin/project_requests/<int:request_id>")
def admin_project_request_detail(request_id):
    r = admin_required()
    if r is not True:
        return r

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)

    cursor.execute("""
        SELECT
            r.request_id,
            r.user_id,
            r.name,
            r.district,
            r.room_type,
            r.facilities,
            r.location,
            r.common_sqm,
            r.p_lat,
            r.p_lng,
            r.cover_image_path,
            r.status,
            r.admin_note,
            r.reviewed_by,
            r.reviewed_at,
            r.created_at,
            u.username
        FROM tb_project_requests r
        LEFT JOIN tb_users u ON u.user_id = r.user_id
        WHERE r.request_id=%s
        LIMIT 1
    """, (request_id,))
    req = cursor.fetchone()

    if not req:
        cursor.close()
        conn.close()
        flash("ไม่พบคำขอเสนอโครงการ", "danger")
        return redirect(url_for("admin_project_requests"))

    cursor.execute("""
        SELECT doc_id, doc_path, uploaded_at
        FROM tb_project_request_docs
        WHERE request_id=%s
        ORDER BY doc_id ASC
    """, (request_id,))
    docs = cursor.fetchall() or []

    cursor.close()
    conn.close()

    return render_template(
        "admin_project_request_detail.html",
        req={k: normalize_value(v) for k, v in req.items()},
        docs=normalize_rows(docs)
    )

# ------------------------------------------------------------
# Route: /admin/project_requests/<int:request_id>/approve  |  methods: POST
# Handler: admin_approve_project_request
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/admin/project_requests/<int:request_id>/approve", methods=["POST"])
def admin_approve_project_request(request_id):
    r = admin_required()
    if r is not True:
        return r

    ensure_upload_dirs()
    admin_id = session["user_id"]

    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)

    try:
        cur.execute("""
            SELECT *
            FROM tb_project_requests
            WHERE request_id=%s
            LIMIT 1
        """, (request_id,))
        req = cur.fetchone()

        if not req:
            flash("ไม่พบคำขอเสนอโครงการ", "danger")
            return redirect(url_for("admin_project_requests"))

        if req.get("status") != "pending":
            flash("คำขอนี้ถูกดำเนินการแล้ว", "warning")
            return redirect(url_for("admin_project_request_detail", request_id=request_id))

        # เช็กว่ามีโครงการนี้แล้วหรือยัง
        cur.execute("""
            SELECT project_id
            FROM tb_projects
            WHERE LOWER(name) = LOWER(%s)
            LIMIT 1
        """, (req["name"],))
        exists_project = cur.fetchone()

        if exists_project:
            cur2 = conn.cursor()
            cur2.execute("""
                UPDATE tb_project_requests
                SET status='approved',
                    reviewed_by=%s,
                    reviewed_at=NOW(),
                    admin_note=%s
                WHERE request_id=%s
            """, (admin_id, "พบว่ามีโครงการนี้ในระบบอยู่แล้ว", request_id))
            conn.commit()
            cur2.close()

            flash("มีโครงการนี้อยู่ในระบบแล้ว จึงอัปเดตสถานะคำขอเป็น approved", "success")
            return redirect(url_for("admin_project_request_detail", request_id=request_id))

        # คัดลอกรูปจากคำขอไปเป็นรูปโครงการจริง
        new_cover_path = copy_project_request_image_to_projects(req.get("cover_image_path"))

        cur2 = conn.cursor()

        cur2.execute("""
            INSERT INTO tb_projects
            (name, district, room_type, facilities, location, common_sqm, p_lat, p_lng, cover_image_path)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (
            req.get("name"),
            req.get("district"),
            req.get("room_type"),
            req.get("facilities"),
            req.get("location"),
            req.get("common_sqm"),
            req.get("p_lat"),
            req.get("p_lng"),
            new_cover_path
        ))

        cur2.execute("""
            UPDATE tb_project_requests
            SET status='approved',
                reviewed_by=%s,
                reviewed_at=NOW(),
                admin_note=NULL
            WHERE request_id=%s
        """, (admin_id, request_id))

        conn.commit()
        cur2.close()

        flash("อนุมัติโครงการแล้ว", "success")
        return redirect(url_for("admin_project_request_detail", request_id=request_id))

    except mysql.connector.Error as err:
        conn.rollback()
        flash(f"อนุมัติคำขอไม่สำเร็จ: {err}", "danger")
        return redirect(url_for("admin_project_request_detail", request_id=request_id))

    finally:
        cur.close()
        conn.close()

# ------------------------------------------------------------
# Route: /admin/project_requests/<int:request_id>/reject  |  methods: POST
# Handler: admin_reject_project_request
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/admin/project_requests/<int:request_id>/reject", methods=["POST"])
def admin_reject_project_request(request_id):
    r = admin_required()
    if r is not True:
        return r

    admin_id = session["user_id"]
    reason = (request.form.get("admin_note") or "").strip() or None

    conn = get_db_connection()
    cur = conn.cursor()

    try:
        cur.execute("""
            UPDATE tb_project_requests
            SET status='rejected',
                reviewed_by=%s,
                reviewed_at=NOW(),
                admin_note=%s
            WHERE request_id=%s
        """, (admin_id, reason, request_id))
        conn.commit()
        flash("ปฏิเสธคำขอเสนอโครงการแล้ว", "success")
    except mysql.connector.Error as err:
        conn.rollback()
        flash(f"ปฏิเสธคำขอไม่สำเร็จ: {err}", "danger")
    finally:
        cur.close()
        conn.close()

    return redirect(url_for("admin_project_request_detail", request_id=request_id))

# ------------------------------------------------------------
# Route: /admin/project_requests/<int:request_id>/delete  |  methods: POST
# Handler: admin_delete_project_request
# ประเภทการตอบกลับ: OTHER
# ------------------------------------------------------------
@app.route("/admin/project_requests/<int:request_id>/delete", methods=["POST"])
def admin_delete_project_request(request_id):
    r = admin_required()
    if r is not True:
        return r

    conn = get_db_connection()
    cur = conn.cursor(dictionary=True)

    try:
        # หา request
        cur.execute("""
            SELECT request_id, name, status
            FROM tb_project_requests
            WHERE request_id=%s
            LIMIT 1
        """, (request_id,))
        req = cur.fetchone()

        if not req:
            flash("ไม่พบคำขอเสนอโครงการ", "danger")
            return redirect(url_for("admin_project_requests"))

        cur2 = conn.cursor()

        # ถ้า approved ให้ลบโครงการที่ชื่อเดียวกันก่อน
        # (ใช้วิธีนี้ได้ถ้าชื่อโครงการไม่ซ้ำ/ไม่ถูกเปลี่ยนชื่อ)
        if req.get("status") == "approved":
            cur.execute("""
                SELECT project_id
                FROM tb_projects
                WHERE LOWER(name) = LOWER(%s)
                LIMIT 1
            """, (req["name"],))
            project = cur.fetchone()

            if project:
                cur2.execute("""
                    DELETE FROM tb_projects
                    WHERE project_id=%s
                """, (project["project_id"],))

        # ลบ request
        # tb_project_request_docs จะหายตามเอง เพราะ ON DELETE CASCADE
        cur2.execute("""
            DELETE FROM tb_project_requests
            WHERE request_id=%s
        """, (request_id,))

        conn.commit()
        cur2.close()

        flash("ลบโครงการเรียบร้อยแล้ว", "success")
        return redirect(url_for("admin_project_requests"))

    except mysql.connector.Error as err:
        conn.rollback()
        flash(f"ลบไม่สำเร็จ: {err}", "danger")
        return redirect(url_for("admin_project_request_detail", request_id=request_id))

    finally:
        cur.close()
        conn.close()

# ============================================================
# ENTRYPOINT
# ============================================================

if __name__ == "__main__":
    ensure_upload_dirs()
    print("✅ RUNNING:", __file__)
    app.run(debug=True)
