import os
from pie_data import PIE

pie_root = os.environ["PIE_PATH"]

imdb = PIE(data_path=pie_root)

# This extracts annotated frames only (recommended)
imdb.extract_and_save_images(extract_frame_type="annotated")