import numpy as np
import cv2
import pickle
import tensorflow as tf
from flask import Flask, request, render_template_string

app = Flask(__name__)

MODEL_PATH = 'model_project.h5' 
SCALER_PATH = 'scaler.pkl'
IMG_SIZE = (224, 224)    
CLASS_NAMES = ['kelas_1', 'kelas_2'] 
USE_GRAY = True  
USE_SCALER = False                
FLATTEN = False  

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = None
    if SCALER_PATH is not None:
        with open(SCALER_PATH, 'rb') as f:
            scaler = pickle.load(f)
    print("System Loaded Successfully")
except Exception as e:
    print(f"Error loading system: {e}")

def preprocess_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.resize(img, IMG_SIZE)

    if USE_GRAY:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img = img.astype('float32') / 255.0 

    if FLATTEN:
        x = img.reshape(1, -1)
    elif USE_GRAY:
        x = img.reshape(1, *IMG_SIZE, 1) 
    else:
        x = img.reshape(1, *IMG_SIZE, 3) 

    if USE_SCALER and scaler is not None:
        x = scaler.transform(x)
    return x

@app.route('/', methods=['GET'])
def home():
    return render_template_string("""
    <div style="text-align:center; padding:50px;">
        <h1>Model Project Classifier</h1>
        <form action="/predict" method="post" enctype="multipart/form-data">
            <input type="file" name="file" required><br><br>
            <button type="submit">Prediksi</button>
        </form>
    </div>
    """)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        file = request.files['file']
        data = preprocess_image(file.read())
        probs = model.predict(data)[0]

        idx = int(np.argmax(probs))
        label = CLASS_NAMES[idx]
        confidence = float(probs[idx]) * 100
        return f"<h2 style='text-align:center'>Hasil: {label} ({confidence:.2f}%)</h2><center><a href='/'>Kembali</a></center>"
    except Exception as e:
        return f"Error: {e}"

if __name__ == '__main__':
    # Port 7860 wajib untuk Hugging Face Spaces
    port = int(os.environ.get('PORT', 7860))  # Render menyuntikkan PORT; default 7860 (standar HF)
    app.run(host='0.0.0.0', port=port)

