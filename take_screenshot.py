"""Launch GUI, wait for it to fully load, take screenshot, save and close."""
import threading, time, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tkinter as tk
from PIL import ImageGrab

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "images", "gui_screenshot.png")

def grab_and_close(root):
    time.sleep(4)                          # wait for model to load
    root.update()
    x = root.winfo_rootx(); y = root.winfo_rooty()
    w = root.winfo_width(); h = root.winfo_height()
    img = ImageGrab.grab(bbox=(x, y, x+w, y+h))
    img.save(OUT)
    print(f"Screenshot saved: {OUT}")
    root.after(100, root.destroy)

from gui_inference import BirdGUI
root = tk.Tk()
app  = BirdGUI(root)
threading.Thread(target=grab_and_close, args=(root,), daemon=True).start()
root.mainloop()
