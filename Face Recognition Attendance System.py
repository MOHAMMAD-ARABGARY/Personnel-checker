import os
import csv
import time
import cv2
import numpy as np

FACES_DIR = os.path.join(os.path.expanduser("~"), "Desktop", "Face_Captures")
LOG_FILE = os.path.join(FACES_DIR, "attendance.csv")

THRESHOLD = 85             # کمتر = سختگیرانه‌تر (بین 70 تا 100 تنظیم کن)
ABSENT_SECONDS = 10        # غیبت بیشتر از این مدت = خروج
SAMPLES_PER_PERSON = 10
FACE_SIZE = (100, 100)
ASK_COOLDOWN = 5
CAM_W, CAM_H = 320, 240
DETECT_INTERVAL = 0.5      # فاصله تشخیص وقتی چهره هست (ثانیه)
IDLE_INTERVAL = 1.5        # فاصله تشخیص وقتی کسی نیست
FPS_DELAY = 40             # ms بین فریم‌ها (کاهش مصرف CPU)
MAX_FACES = 2
SHOW = True                # False = بدون پنجره پیش‌نمایش (سبک‌تر)
WINDOW = "Attendance"

os.makedirs(FACES_DIR, exist_ok=True)

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
if detector.empty():
    print("Error loading Haar Cascade!")
    raise SystemExit

if not hasattr(cv2, "face"):
    print("Install: pip uninstall opencv-python && pip install opencv-contrib-python")
    raise SystemExit

recognizer = cv2.face.LBPHFaceRecognizer_create()
names = {}
trained = False


# ---------- ورودی/خروجی تصویر سازگار با مسیر یونیکد ----------
def imread_u(path):
    try:
        data = np.fromfile(path, dtype=np.uint8)
        return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    except Exception:
        return None


def imwrite_u(path, img):
    ok, buf = cv2.imencode(".jpg", img)
    if ok:
        buf.tofile(path)


def prep(gray_face):
    face = cv2.resize(gray_face, FACE_SIZE)
    return cv2.equalizeHist(face)


def train():
    """خواندن عکس‌ها و آموزش مدل"""
    global trained
    images, labels = [], []
    names.clear()
    trained = False
    people = sorted(p for p in os.listdir(FACES_DIR)
                    if os.path.isdir(os.path.join(FACES_DIR, p)))
    idx = 0
    for person in people:
        folder = os.path.join(FACES_DIR, person)
        count = 0
        for fn in os.listdir(folder):
            if not fn.lower().endswith(".jpg"):
                continue
            img = imread_u(os.path.join(folder, fn))
            if img is not None:
                images.append(prep(img))
                labels.append(idx)
                count += 1
        if count:
            names[idx] = person
            idx += 1
    if images:
        recognizer.train(images, np.array(labels))
        trained = True


def log_event(name, event):
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["name", "event", "time"])
        w.writerow([name, event, time.strftime("%Y-%m-%d %H:%M:%S")])


def clean_name(name):
    return "".join(c for c in name if c.isalnum() or c in " _-").strip()


def detect_faces(gray):
    faces = detector.detectMultiScale(gray, 1.3, 5, minSize=(50, 50))
    faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[:MAX_FACES]
    return [tuple(int(v) for v in f) for f in faces]


def show(frame):
    if SHOW:
        cv2.imshow(WINDOW, frame)


def ask_name_window(webcam):
    """نام را تایپ کن (انگلیسی). Enter=تایید، Esc=لغو"""
    text = ""
    while True:
        ok, frame = webcam.read()
        if not ok:
            return ""
        cv2.putText(frame, "New person! Name, Enter=OK, Esc=Cancel",
                    (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        cv2.putText(frame, text + "_", (5, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.imshow(WINDOW, frame)   # اینجا حتماً نمایش داده شود
        k = cv2.waitKey(30) & 0xFF
        if k == 13:
            return clean_name(text)
        if k == 27:
            return ""
        if k == 8:
            text = text[:-1]
        elif 32 <= k < 127:
            text += chr(k)


def register_new(webcam, name):
    """گرفتن چند عکس با فاصله زمانی، ذخیره در پوشه شخص"""
    folder = os.path.join(FACES_DIR, name)
    os.makedirs(folder, exist_ok=True)
    count, tries = 0, 0
    while count < SAMPLES_PER_PERSON and tries < 100:
        tries += 1
        ok, frame = webcam.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray)
        if faces:
            x, y, w, h = faces[0]
            face = prep(gray[y:y+h, x:x+w])
            stamp = int(time.time() * 1000)
            imwrite_u(os.path.join(folder, f"{name}_{stamp}.jpg"), face)
            count += 1
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
        cv2.putText(frame, f"Saving {count}/{SAMPLES_PER_PERSON} - move head slightly",
                    (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        cv2.imshow(WINDOW, frame)
        cv2.waitKey(250)
    train()


def main():
    train()
    if os.name == "nt":
        webcam = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    else:
        webcam = cv2.VideoCapture(0)
    if not webcam.isOpened():
        print("Cannot open webcam!")
        return
    webcam.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
    webcam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    last_seen = {}
    inside = set()
    ask_block_until = 0
    last_detect = 0
    results = []   # (x, y, w, h, name, conf)

    while True:
        ok, frame = webcam.read()
        if not ok:
            print("Cannot read webcam!")
            break
        now = time.time()

        interval = DETECT_INTERVAL if results else IDLE_INTERVAL
        if now - last_detect >= interval:
            last_detect = now
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            results = []
            for (x, y, w, h) in detect_faces(gray):
                name, conf = None, 0
                if trained:
                    face = prep(gray[y:y+h, x:x+w])
                    label, conf = recognizer.predict(face)
                    if conf < THRESHOLD and label in names:
                        name = names[label]
                results.append((x, y, w, h, name, conf))

        unknown_found = False
        for (x, y, w, h, name, conf) in results:
            if name is None:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
                cv2.putText(frame, f"Unknown {conf:.0f}", (x, y - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                if now >= ask_block_until:
                    unknown_found = True
                continue
            if name not in inside:
                inside.add(name)
                log_event(name, "IN")
            last_seen[name] = now
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"{name} {conf:.0f}", (x, y - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        for name in list(inside):
            if now - last_seen.get(name, now) > ABSENT_SECONDS:
                inside.discard(name)
                log_event(name, "OUT")

        show(frame)
        key = cv2.waitKey(FPS_DELAY) & 0xFF
        if key == ord("q") or key == 27:
            break

        if unknown_found:
            name = ask_name_window(webcam)
            results = []
            if name:
                register_new(webcam, name)
                inside.add(name)
                log_event(name, "IN")
                last_seen[name] = time.time()
            else:
                ask_block_until = time.time() + ASK_COOLDOWN
            last_detect = time.time()

    for name in inside:
        log_event(name, "OUT")
    webcam.release()
    cv2.destroyAllWindows()
    print("Program finished!")


if __name__ == "__main__":
    main()
