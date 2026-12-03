# Face Recognition Attendance System

A desktop application that marks student attendance using face recognition. Built with Python, Tkinter and OpenCV (LBPH face recognizer), with SQLite for storage.

## Features

- **Student registration**: capture 30 face samples per student through the webcam
- **Model training**: train the LBPH recognizer with one click
- **Live attendance**: recognizes faces in real time and logs **Entry** or **Exit**
- **Duplicate protection**: each student is logged once per mode per day
- **Recent check-ins**: live list of the latest attendance records
- **Reports**: view all records, filter by date, and export to CSV
- **Student management**: delete a student along with their face data
- **Modern dark UI**: large centered camera view that scales with the window

## Requirements

- Python 3.8 or newer
- A working webcam
- Tkinter (included with Python on Windows and macOS; on Linux run `sudo apt install python3-tk`)

## Installation

```bash
git clone https://github.com/YOUR_USERNAME/face-attendance.git
cd face-attendance
pip install -r requirements.txt
```

> Note: install `opencv-contrib-python`, not plain `opencv-python`. The face recognizer module lives in the contrib package.

## Usage

```bash
python face_attendance.py
```

1. **Register Student**: enter a numeric Student ID and the name, then click **Register & Capture**. Look at the camera until the progress bar reaches 30 / 30.
2. **Train Model**: click **Train Recognizer**. Repeat this step whenever you add or delete a student.
3. **Attendance**: choose **Entry** or **Exit**, then click **Start Attendance**. Recognized students are logged automatically.
4. **Reports**: click **View / Export Report** to browse records, filter by date (`YYYY-MM-DD`) and export to CSV.

## Project Structure

```
face-attendance/
├── face_attendance.py   # main application
├── requirements.txt     # Python dependencies
├── README.md
├── .gitignore
│
│   (created automatically when you run the app)
├── dataset/             # captured face images, one folder per student ID
├── trainer.yml          # trained recognizer model
└── attendance.db        # SQLite database (students and attendance records)
```

## Configuration

Settings are at the top of `face_attendance.py`:

| Setting | Default | Description |
|---|---|---|
| `SAMPLES_NEEDED` | 30 | Face samples captured per student |
| `CONFIDENCE_THRESHOLD` | 65 | Match strictness (lower = stricter). Raise it if known faces show as "Unknown" |
| `CAMERA_INDEX` | 0 | Webcam to use (try 1 for an external camera) |

## Tips for Better Accuracy

- Register in good, even lighting, facing the camera directly
- Move your head slightly during capture to vary the samples
- Register under the same lighting conditions used for attendance
- Retrain after adding or removing students

## Privacy Note

The `dataset/`, `trainer.yml` and `attendance.db` files contain personal data (face images and names). They are excluded from version control by `.gitignore`. Do not upload them to a public repository, and get consent from everyone whose face you register.

## Tech Stack

Python · Tkinter · OpenCV · Pillow · NumPy · SQLite

## License

Add a license of your choice (for example MIT) before sharing publicly.