from flask import Flask, request, render_template, send_from_directory
from ultralytics import YOLO
import os

import yaml
from moviepy.video.io.VideoFileClip import VideoFileClip

app = Flask(__name__)
model = YOLO("best.pt")

# Load class names from data.yaml

with open('E:\Projects\Yolov8 Object Detection\Plastic recyclable detection.v2i.yolov8\data.yaml', 'r') as f:
    data = yaml.safe_load(f)
    class_names = data['names']

UPLOAD_FOLDER = 'uploads'
RESULT_FOLDER = 'results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULT_FOLDER, exist_ok=True)

def convert_avi_to_mp4(src_path, dest_path):
    clip = VideoFileClip(src_path)
    clip.write_videofile(dest_path, codec="libx264")
    clip.close()

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        file = request.files['media']
        selected_classes = request.form.getlist('classes')
        
        if file:
            filename = file.filename
            media_path = os.path.join(UPLOAD_FOLDER, filename)
            file.save(media_path)

            ext = os.path.splitext(filename)[1].lower()
            if ext in ['.mp4', '.avi', '.mov', '.mkv']:
                # For videos, no filtering or counting
                model.predict(media_path, save=True, project=RESULT_FOLDER, name=f"result_{os.path.splitext(filename)[0]}", exist_ok=True)
                
                result_video_name = f"result_{os.path.splitext(filename)[0]}.mp4"
                result_video_path = os.path.join(RESULT_FOLDER, result_video_name)

                predicted_video_folder = os.path.join(RESULT_FOLDER, f"result_{os.path.splitext(filename)[0]}")
                predicted_video_files = [f for f in os.listdir(predicted_video_folder) if f.endswith(('.avi'))]

                if predicted_video_files:
                    predicted_avi_path = os.path.join(predicted_video_folder, predicted_video_files[0])
                    
                    if os.path.exists(result_video_path):
                        os.remove(result_video_path)
                    
                    convert_avi_to_mp4(predicted_avi_path, result_video_path)
                    
                    os.remove(predicted_avi_path)
                    os.rmdir(predicted_video_folder)

                return render_template('result.html', result_media=result_video_name, media_type='video', object_counts={})
            else:
                # For images, with filtering and counting
                class_indices = [i for i, name in enumerate(class_names) if name in selected_classes]
                results = model.predict(media_path, classes=class_indices)

                object_counts = {name: 0 for name in selected_classes}
                for result in results:
                    for box in result.boxes:
                        class_id = int(box.cls)
                        class_name = class_names[class_id]
                        if class_name in object_counts:
                            object_counts[class_name] += 1

                result_img_name = 'result_' + filename
                result_img_path = os.path.join(RESULT_FOLDER, result_img_name)
                results[0].save(result_img_path)
                return render_template('result.html', result_media=result_img_name, media_type='image', object_counts=object_counts)

    return render_template('index.html', classes=class_names)

@app.route('/results/<filename>')
def result_media(filename):
    return send_from_directory(RESULT_FOLDER, filename)

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
