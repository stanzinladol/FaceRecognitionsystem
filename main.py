"""
Face Recognition Attendance System
----------------------------------
Install:  pip install opencv-contrib-python pillow numpy
Run:      python face_attendance.py
"""

import csv
import os
import shutil
import sqlite3
import tkinter as tk
from datetime import datetime
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

# ----------------------------- Configuration -----------------------------
DATASET_DIR = "dataset"
MODEL_FILE = "trainer.yml"
DB_FILE = "attendance.db"
SAMPLES_NEEDED = 30
CONFIDENCE_THRESHOLD = 65      # LBPH: lower = better match. Raise if too many "Unknown"
FACE_SIZE = (200, 200)
CAMERA_INDEX = 0

# ------------------------------- Colour theme -------------------------------
BG = "#0B1220"
PANEL = "#131C2E"
CARD = "#1A2540"
INPUT = "#0F1729"
BORDER = "#2A3757"
TEXT = "#E5E9F0"
MUTED = "#8B97AD"
ACCENT = "#3B82F6"
SUCCESS = "#10B981"
DANGER = "#EF4444"
WARN = "#F59E0B"
PURPLE = "#8B5CF6"

FONT = "Helvetica"


def lighten(hex_color, amount=25):
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02x%02x%02x" % (min(r + amount, 255), min(g + amount, 255), min(b + amount, 255))


class FlatButton(tk.Label):
    """Cross-platform flat button (tk.Button ignores colours on macOS)."""

    def __init__(self, parent, text, command, bg=ACCENT, fg="white", pady=10, **kw):
        super().__init__(parent, text=text, bg=bg, fg=fg, cursor="hand2",
                         font=(FONT, 11, "bold"), pady=pady, **kw)
        self._bg, self._hover, self._command = bg, lighten(bg), command
        self.bind("<Enter>", lambda e: self.config(bg=self._hover))
        self.bind("<Leave>", lambda e: self.config(bg=self._bg))
        self.bind("<ButtonRelease-1>", lambda e: self._command())


class AttendanceApp:
    def __init__(self, root):
        self.root = root
        root.title("Face Recognition Attendance System")
        root.configure(bg=BG)
        root.geometry("1400x850")
        root.minsize(1100, 700)

        os.makedirs(DATASET_DIR, exist_ok=True)
        self.init_db()

        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        self.recognizer = None
        self.names = {}

        self.cap = None
        self.state = "idle"          # idle | capture | attendance
        self.mode = tk.StringVar(value="Entry")
        self.capture_id = None
        self.capture_count = 0
        self.capture_skip = 0
        self.photo = None
        self.marked = set()

        self.build_ui()
        self.show_placeholder()
        self.load_model()
        self.loop()
        root.protocol("WM_DELETE_WINDOW", self.exit_app)

    # ------------------------------ Database ------------------------------
    def init_db(self):
        self.db = sqlite3.connect(DB_FILE)
        self.db.execute("CREATE TABLE IF NOT EXISTS students "
                        "(id INTEGER PRIMARY KEY, name TEXT NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS attendance "
                        "(rec_id INTEGER PRIMARY KEY AUTOINCREMENT, student_id INTEGER, "
                        "name TEXT, date TEXT, time TEXT, mode TEXT)")
        self.db.commit()

    # -------------------------------- UI --------------------------------
    def build_ui(self):
        root = self.root
        root.grid_columnconfigure(0, weight=1)
        root.grid_rowconfigure(1, weight=1)

        # Header
        header = tk.Frame(root, bg=PANEL, height=64)
        header.grid(row=0, column=0, columnspan=2, sticky="ew")
        header.grid_propagate(False)
        tk.Label(header, text="Face Recognition Attendance System", bg=PANEL, fg=TEXT,
                 font=(FONT, 20, "bold")).place(relx=0.5, rely=0.5, anchor="center")
        tk.Frame(root, bg=ACCENT, height=2).grid(row=0, column=0, columnspan=2, sticky="sew")

        # ---- Centre: camera ----
        center = tk.Frame(root, bg=BG)
        center.grid(row=1, column=0, sticky="nsew", padx=20, pady=15)
        center.grid_columnconfigure(0, weight=1)
        center.grid_rowconfigure(0, weight=1)

        self.stage = tk.Frame(center, bg=BG)
        self.stage.grid(row=0, column=0, sticky="nsew")
        self.video_label = tk.Label(self.stage, bg="black", fg=MUTED, font=(FONT, 14),
                                    bd=0, highlightthickness=0)
        self.video_label.place(relx=0.5, rely=0.5, anchor="center")   # centred

        self.status_label = tk.Label(center, text="Camera is off", bg=BG, fg=MUTED,
                                     font=(FONT, 12))
        self.status_label.grid(row=1, column=0, pady=(10, 4))

        tk.Label(center, text="Face Capture Progress", bg=BG, fg=TEXT,
                 font=(FONT, 11, "bold")).grid(row=2, column=0)

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Pro.Horizontal.TProgressbar", troughcolor=INPUT, background=ACCENT,
                        bordercolor=BORDER, lightcolor=ACCENT, darkcolor=ACCENT, thickness=14)
        style.configure("Treeview", background=CARD, fieldbackground=CARD, foreground=TEXT,
                        rowheight=28, borderwidth=0, font=(FONT, 11))
        style.configure("Treeview.Heading", background=PANEL, foreground=TEXT,
                        font=(FONT, 11, "bold"), relief="flat")
        style.map("Treeview", background=[("selected", ACCENT)])

        self.progress = ttk.Progressbar(center, style="Pro.Horizontal.TProgressbar",
                                        maximum=SAMPLES_NEEDED, length=500)
        self.progress.grid(row=3, column=0, pady=6, sticky="ew", padx=120)
        self.progress_label = tk.Label(center, text=f"0 / {SAMPLES_NEEDED} samples",
                                       bg=BG, fg=MUTED, font=(FONT, 10))
        self.progress_label.grid(row=4, column=0)

        # ---- Right: control panel ----
        panel = tk.Frame(root, bg=PANEL, width=340)
        panel.grid(row=1, column=1, sticky="ns", padx=(0, 20), pady=15)
        panel.grid_propagate(False)
        inner = tk.Frame(panel, bg=PANEL)
        inner.pack(fill="both", expand=True, padx=20, pady=18)

        def heading(text):
            tk.Label(inner, text=text, bg=PANEL, fg=TEXT, font=(FONT, 12, "bold"),
                     anchor="w").pack(fill="x", pady=(14, 6))

        def field(label):
            tk.Label(inner, text=label, bg=PANEL, fg=MUTED, font=(FONT, 10),
                     anchor="w").pack(fill="x")
            e = tk.Entry(inner, bg=INPUT, fg=TEXT, insertbackground=TEXT, relief="flat",
                         font=(FONT, 12), highlightthickness=1, highlightbackground=BORDER,
                         highlightcolor=ACCENT)
            e.pack(fill="x", ipady=7, pady=(2, 8))
            return e

        heading("1.  Register Student")
        self.id_entry = field("Student ID (number)")
        self.name_entry = field("Student Name")
        row = tk.Frame(inner, bg=PANEL)
        row.pack(fill="x")
        row.grid_columnconfigure((0, 1), weight=1, uniform="a")
        FlatButton(row, "Register & Capture", self.register_student, ACCENT).grid(
            row=0, column=0, sticky="ew", padx=(0, 4))
        FlatButton(row, "Delete Student", self.delete_student, DANGER).grid(
            row=0, column=1, sticky="ew", padx=(4, 0))

        heading("2.  Train Model")
        FlatButton(inner, "Train Recognizer", self.train_model, WARN).pack(fill="x")

        heading("3.  Attendance")
        mrow = tk.Frame(inner, bg=PANEL)
        mrow.pack(fill="x", pady=(0, 8))
        tk.Label(mrow, text="Mode:", bg=PANEL, fg=MUTED, font=(FONT, 11)).pack(side="left")
        for m in ("Entry", "Exit"):
            tk.Radiobutton(mrow, text=m, value=m, variable=self.mode, bg=PANEL, fg=TEXT,
                           selectcolor=INPUT, activebackground=PANEL, activeforeground=TEXT,
                           font=(FONT, 11), command=self.update_status).pack(side="left", padx=10)
        row = tk.Frame(inner, bg=PANEL)
        row.pack(fill="x")
        row.grid_columnconfigure((0, 1), weight=1, uniform="b")
        FlatButton(row, "Start Attendance", self.start_attendance, SUCCESS).grid(
            row=0, column=0, sticky="ew", padx=(0, 4))
        FlatButton(row, "Stop Camera", self.stop_camera, DANGER).grid(
            row=0, column=1, sticky="ew", padx=(4, 0))

        heading("4.  Reports")
        FlatButton(inner, "View / Export Report", self.show_report, PURPLE).pack(fill="x")

        heading("Recent check-ins")
        self.recent = tk.Listbox(inner, bg=CARD, fg=TEXT, relief="flat", height=6,
                                 font=(FONT, 10), highlightthickness=1,
                                 highlightbackground=BORDER, selectbackground=ACCENT,
                                 activestyle="none")
        self.recent.pack(fill="both", expand=True)

        FlatButton(inner, "Exit Application", self.exit_app, "#475569").pack(
            fill="x", side="bottom", pady=(14, 0))

    # ---------------------------- Helper methods ----------------------------
    def set_status(self, text, color=MUTED):
        self.status_label.config(text=text, fg=color)

    def update_status(self):
        if self.state == "attendance":
            self.set_status(f"Attendance running  |  Mode: {self.mode.get()}", SUCCESS)

    def show_placeholder(self):
        self.photo = None
        self.video_label.config(image="", text="\n\n      Camera is off      \n\n",
                                width=60, height=18)

    def open_camera(self):
        if self.cap is None or not self.cap.isOpened():
            self.cap = cv2.VideoCapture(CAMERA_INDEX)
            if not self.cap.isOpened():
                self.cap = None
                messagebox.showerror("Camera", "Could not open the camera.")
                return False
        return True

    def stop_camera(self):
        self.state = "idle"
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.show_placeholder()
        self.set_status("Camera stopped", MUTED)

    # ------------------------------ Registration ------------------------------
    def register_student(self):
        sid, name = self.id_entry.get().strip(), self.name_entry.get().strip()
        if not sid.isdigit():
            messagebox.showwarning("Invalid ID", "Student ID must be a number.")
            return
        if not name:
            messagebox.showwarning("Missing name", "Please enter the student's name.")
            return
        if not self.open_camera():
            return

        sid = int(sid)
        self.db.execute("INSERT OR REPLACE INTO students (id, name) VALUES (?, ?)", (sid, name))
        self.db.commit()

        folder = os.path.join(DATASET_DIR, str(sid))
        if os.path.isdir(folder):
            shutil.rmtree(folder)
        os.makedirs(folder)

        self.capture_id, self.capture_count, self.capture_skip = sid, 0, 0
        self.progress["value"] = 0
        self.progress_label.config(text=f"0 / {SAMPLES_NEEDED} samples")
        self.state = "capture"
        self.set_status(f"Capturing faces for {name} - look at the camera", WARN)

    def delete_student(self):
        sid = self.id_entry.get().strip()
        if not sid.isdigit():
            messagebox.showwarning("Invalid ID", "Enter the Student ID to delete.")
            return
        sid = int(sid)
        row = self.db.execute("SELECT name FROM students WHERE id=?", (sid,)).fetchone()
        if not row:
            messagebox.showinfo("Not found", f"No student with ID {sid}.")
            return
        if not messagebox.askyesno("Confirm", f"Delete {row[0]} (ID {sid}) and all face data?"):
            return
        self.db.execute("DELETE FROM students WHERE id=?", (sid,))
        self.db.commit()
        shutil.rmtree(os.path.join(DATASET_DIR, str(sid)), ignore_errors=True)
        messagebox.showinfo("Deleted", "Student removed. Please retrain the recognizer.")

    # -------------------------------- Training --------------------------------
    def train_model(self):
        try:
            recognizer = cv2.face.LBPHFaceRecognizer_create()
        except AttributeError:
            messagebox.showerror("Missing module",
                                 "Install opencv-contrib-python:\n\npip install opencv-contrib-python")
            return

        faces, labels = [], []
        for folder in os.listdir(DATASET_DIR):
            path = os.path.join(DATASET_DIR, folder)
            if not (folder.isdigit() and os.path.isdir(path)):
                continue
            for f in os.listdir(path):
                img = cv2.imread(os.path.join(path, f), cv2.IMREAD_GRAYSCALE)
                if img is not None:
                    faces.append(img)
                    labels.append(int(folder))

        if not faces:
            messagebox.showwarning("No data", "Register at least one student first.")
            return
        recognizer.train(faces, np.array(labels))
        recognizer.write(MODEL_FILE)
        self.load_model()
        messagebox.showinfo("Training complete",
                            f"Trained on {len(faces)} images of {len(set(labels))} student(s).")

    def load_model(self):
        self.names = dict(self.db.execute("SELECT id, name FROM students").fetchall())
        if os.path.exists(MODEL_FILE):
            try:
                self.recognizer = cv2.face.LBPHFaceRecognizer_create()
                self.recognizer.read(MODEL_FILE)
            except AttributeError:
                self.recognizer = None

    # -------------------------------- Attendance --------------------------------
    def start_attendance(self):
        if self.recognizer is None:
            messagebox.showwarning("No model", "Train the recognizer before starting attendance.")
            return
        self.names = dict(self.db.execute("SELECT id, name FROM students").fetchall())
        if not self.open_camera():
            return
        self.state = "attendance"
        self.progress["value"] = 0
        self.progress_label.config(text=f"0 / {SAMPLES_NEEDED} samples")
        self.update_status()

    def mark_attendance(self, sid):
        today = datetime.now().strftime("%Y-%m-%d")
        mode = self.mode.get()
        key = (sid, mode, today)
        if key in self.marked:
            return
        exists = self.db.execute(
            "SELECT 1 FROM attendance WHERE student_id=? AND mode=? AND date=?",
            (sid, mode, today)).fetchone()
        self.marked.add(key)
        if exists:
            return
        now = datetime.now().strftime("%H:%M:%S")
        name = self.names.get(sid, "Unknown")
        self.db.execute("INSERT INTO attendance (student_id, name, date, time, mode) "
                        "VALUES (?, ?, ?, ?, ?)", (sid, name, today, now, mode))
        self.db.commit()
        self.recent.insert(0, f"{now}   {name}  ({mode})")

    # ------------------------------- Camera loop -------------------------------
    def loop(self):
        if self.cap is not None:
            ok, frame = self.cap.read()
            if ok:
                frame = cv2.flip(frame, 1)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.cascade.detectMultiScale(gray, 1.2, 5, minSize=(80, 80))

                if self.state == "capture":
                    self.handle_capture(frame, gray, faces)
                elif self.state == "attendance":
                    self.handle_attendance(frame, gray, faces)
                self.show_frame(frame)
        self.root.after(15, self.loop)

    def handle_capture(self, frame, gray, faces):
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (246, 130, 59), 2)
        if len(faces) == 0:
            return
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        self.capture_skip += 1
        if self.capture_skip % 3:        # take every 3rd frame for variety
            return
        face = cv2.equalizeHist(cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE))
        cv2.imwrite(os.path.join(DATASET_DIR, str(self.capture_id),
                                 f"{self.capture_count}.jpg"), face)
        self.capture_count += 1
        self.progress["value"] = self.capture_count
        self.progress_label.config(text=f"{self.capture_count} / {SAMPLES_NEEDED} samples")
        if self.capture_count >= SAMPLES_NEEDED:
            self.state = "idle"
            self.set_status("Capture complete - now click Train Recognizer", SUCCESS)
            messagebox.showinfo("Done", "Face samples captured.\nClick 'Train Recognizer' next.")

    def handle_attendance(self, frame, gray, faces):
        for (x, y, w, h) in faces:
            face = cv2.equalizeHist(cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE))
            label, conf = self.recognizer.predict(face)
            if conf < CONFIDENCE_THRESHOLD and label in self.names:
                text, color = self.names[label], (129, 185, 16)    # green (BGR)
                self.mark_attendance(label)
            else:
                text, color = "Unknown", (68, 68, 239)             # red (BGR)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.rectangle(frame, (x, y - 30), (x + w, y), color, -1)
            cv2.putText(frame, text, (x + 6, y - 9), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 255, 255), 2)

    def show_frame(self, frame):
        aw = self.stage.winfo_width() - 10
        ah = self.stage.winfo_height() - 10
        if aw < 100 or ah < 100:
            return
        h, w = frame.shape[:2]
        scale = min(aw / w, ah / h)               # fill the space, keep aspect ratio
        frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        self.photo = ImageTk.PhotoImage(img)
        self.video_label.config(image=self.photo, text="", width=0, height=0)

    # --------------------------------- Reports ---------------------------------
    def show_report(self):
        win = tk.Toplevel(self.root)
        win.title("Attendance Report")
        win.geometry("820x520")
        win.configure(bg=BG)

        top = tk.Frame(win, bg=BG)
        top.pack(fill="x", padx=15, pady=12)
        tk.Label(top, text="Date (YYYY-MM-DD):", bg=BG, fg=MUTED, font=(FONT, 11)).pack(side="left")
        date_entry = tk.Entry(top, bg=INPUT, fg=TEXT, insertbackground=TEXT, relief="flat",
                              font=(FONT, 11), width=14, highlightthickness=1,
                              highlightbackground=BORDER, highlightcolor=ACCENT)
        date_entry.pack(side="left", padx=8, ipady=5)

        cols = ("Student ID", "Name", "Date", "Time", "Mode")
        tree = ttk.Treeview(win, columns=cols, show="headings")
        for c in cols:
            tree.heading(c, text=c)
            tree.column(c, anchor="center", width=140)
        tree.pack(fill="both", expand=True, padx=15)

        def load(date=None):
            tree.delete(*tree.get_children())
            q = "SELECT student_id, name, date, time, mode FROM attendance"
            rows = (self.db.execute(q + " WHERE date=? ORDER BY rec_id DESC", (date,))
                    if date else self.db.execute(q + " ORDER BY rec_id DESC")).fetchall()
            for r in rows:
                tree.insert("", "end", values=r)

        def export():
            rows = [tree.item(i)["values"] for i in tree.get_children()]
            if not rows:
                messagebox.showinfo("Export", "Nothing to export.", parent=win)
                return
            path = filedialog.asksaveasfilename(
                parent=win, defaultextension=".csv", filetypes=[("CSV file", "*.csv")],
                initialfile=f"attendance_{datetime.now():%Y%m%d}.csv")
            if path:
                with open(path, "w", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow(cols)
                    writer.writerows(rows)
                messagebox.showinfo("Export", "Report exported successfully.", parent=win)

        FlatButton(top, "Filter", lambda: load(date_entry.get().strip() or None),
                   ACCENT, padx=18, pady=6).pack(side="left", padx=4)
        FlatButton(top, "Show All", lambda: (date_entry.delete(0, "end"), load()),
                   "#475569", padx=18, pady=6).pack(side="left", padx=4)
        FlatButton(top, "Export CSV", export, SUCCESS, padx=18, pady=6).pack(side="right")
        tk.Frame(win, bg=BG, height=12).pack()
        load()

    # ---------------------------------- Exit ----------------------------------
    def exit_app(self):
        if self.cap is not None:
            self.cap.release()
        self.db.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    AttendanceApp(root)
    root.mainloop()