
import os
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))

subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "--disable-pip-version-check", "-r",
    os.path.join(HERE, "requirements.txt")
])

import cv2
import numpy as np
import onnxruntime

options = onnxruntime.SessionOptions()
options.enable_cpu_mem_arena = False

encoder = onnxruntime.InferenceSession(
    os.path.join(HERE, "vision_encoder_uint8.onnx"), options
)

decoder = onnxruntime.InferenceSession(
    os.path.join(HERE, "prompt_encoder_mask_decoder_uint8.onnx"), options
)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

WHITE = (255, 255, 255)
YELLOW = (0, 255, 255)
GREEN = (0, 220, 0)
RED = (0, 0, 255)
DARK_GRAY = (30, 30, 30)
FONT = cv2.FONT_HERSHEY_SIMPLEX

state = {
    "photo": None,
    "features": None,
    "clicks": [],
    "guesses": None,
    "level": 2,
    "mask": None,
}


def study_photo(photo):
    resized = cv2.resize(photo, (1024, 1024))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    normalized = (rgb / 255.0 - MEAN) / STD

    ai_input = normalized.astype(np.float32).transpose(2, 0, 1)[None]
    raw_notes = encoder.run(None, {"pixel_values": ai_input})

    if state["photo"] is photo:
        state["features"] = {
            f"image_embeddings.{i}": note
            for i, note in enumerate(raw_notes)
        }


def ask_sam(features, images_size, clicks):
    height, width = images_size

    scaled_points = []
    labels = []

    for x, y, label in clicks:
        scaled_x = x * 1024 / width
        scaled_y = y * 1024 / height

        scaled_points.append([scaled_x, scaled_y])
        labels.append(label)

    feeds = {
        "input_points": np.array(
            scaled_points, dtype=np.float32
        )[None, None],

        "input_labels": np.array(
            labels, dtype=np.int64
        )[None, None],

        "input_boxes": np.zeros((1, 0, 4), dtype=np.float32),
    }

    all_inputs = {**feeds, **features}
    guesses = decoder.run(None, all_inputs)[1][0, 0]

    return guesses


def pick_best_mask(guesses, image_size, clicks, level):
    height, width = image_size

    sorted_guesses = sorted(
        guesses, key=lambda m: (m > 0).sum()
    )

    chosen_guess = sorted_guesses[level]

    mask = (
        cv2.resize(chosen_guess, (width, height)) > 0
    ).astype(np.uint8)

    cleaned_mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((5, 5), np.uint8)
    )

    _, pieces = cv2.connectedComponents(cleaned_mask)

    clicked_pieces = [
        pieces[y, x]
        for x, y, label in clicks
        if label == 1 and pieces[y, x] > 0
    ]

    if clicked_pieces:
        return np.isin(pieces, clicked_pieces)

    return mask > 0

def on_mouse (event, x, y, flags, extra):
    if state ["features"] is None:
        return

    if event == cv2.EVENT_FLAG_LBUTTON:
        label = 1

    elif event == cv2.EVENT_FLAG_RBUTTON:
        label = 0

    else:
        return 

    state["clicks"].append((x,y, label))
    photo_size = state ["photo"].shape[:2]

    state ["guesses"] = ask_sam(state["features"], photo_size, state["clicks"])
    state ["mask"] = pick_best_mask(state["guesses"], photo_size, state["clicks"], state["level"])


def draw_overlay(view, help_text):
    if state ["mask"] is not None:
        mask = state ["mask"]
        view [mask] = (view[mask]* 0.5 + np.array(YELLOW)*0.5).astype(np.uint8)

        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view, contours, -1, WHITE,2)

        for x,y, label in state ["clicks"]:
            dot_color = GREEN if label == 1 else RED
            cv2.circle(view, (x,y),7, dot_color, -1)

        cv2.rectangle(view, (0,0), (view.shape[1], 34), DARK_GRAY, -1)
        cv2.putText(view,help_text,(10,23),FONT, 0.5,WHITE, 1)

def save_sticker(photo, mask):
    x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
    transparency = cv2.GaussianBlur(mask.astype(np.uint8)*255, (3,3), 0)

    sticker_full = np.dstack([photo, transparency])
    sticker_cropped = sticker_full[y:y + h, x:x + w]
    
    filename = time.strftime("sticker_%H%M%S.png")
    cv2. imwrite(os.path. join(HERE, filename), sticker_cropped)
    return filename

video = cv2.VideoCapture(0)
cv2.namedWindow("Sticker Maker")
cv2.setMouseCallback("Sticker Maker", on_mouse)

message = ""
message_until = 0

while True:
    ok, frame = video.read()
    if not ok: 
        break 

    if state ["photo"] is None:
        view = cv2.flip(frame, 1)
        help_line = "Point camera at something , then SPACEBAR to freeze | q: QUIT"
    elif state ["features"] is None:
        view = state["photo"].copy ()
        dots = "," *(int(time.time()*3)%4)
        help_line = f"SAM is studying your photo {dots}"

    else:
        view = state["photo"].copy()
        mode_name = ["a part", "bigger", "the whole thing"][state["level"]]
        help_line = f"click this| Right-click: not this | m: {mode_name} | s: save | Spacebar: live"
        
    text_to_show = message if time.time() < message_until else help_line
    draw_overlay(view, text_to_show)
    cv2.imshow("Sticker Maker", view)

    key = chr(cv2.waitKey(1) & 255).lower()
    if key in ("q", "\x1b") or cv2.getWindowProperty("Sticker Maker", cv2.WND_PROP_VISIBLE) == 0:
        break
    
    elif key == " ":
        if state["photo"] is not None:
            state. update(photo=None, features=None, clicks=[], mask=None)
        else:
            frozen = cv2.flip(frame, 1)
            state. update(photo=frozen, features=None, clicks=[], mask=None)
            threading.Thread(target=study_photo, args = (frozen,)).start ()

    elif key == "m" and state ["clicks"]:
        state ["level"] = (state["level"]+1) % 3
        state ["mask"] = pick_best_mask (state["guesses"], state["photo"].shape[:2],state["clicks"],state["level"])

    elif key == "s" and state["mask"] is not None:
        saved_name = save_sticker(state["photo"], state["mask"])
        message = f"Saved {saved_name}!"
        message_until = time.time() + 3
video.release()
cv2.destroyAllWindows()