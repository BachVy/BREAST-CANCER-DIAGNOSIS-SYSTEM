from flask import Flask, render_template, request, jsonify, session
import tensorflow as tf
from PIL import Image
import numpy as np
import os
import requests
import json
import time 
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'default_safe_development_key') 
app.config['UPLOAD_FOLDER'] = 'static/uploads'

# Tải model đã tối ưu
try:
    model = tf.keras.models.load_model('model.keras')
    print("Mô hình đã được tải thành công.")
except Exception as e:
    print(f"Lỗi khi tải mô hình: {e}")
    model = None 

# Định nghĩa lớp chẩn đoán
class_names = ['Lành tính/Bình thường', 'Ác tính/Ung thư vú']
IMG_SIZE = (224, 224) 

PREDICTION_THRESHOLD = 0.5 

# Gọi API
HF_TOKEN = os.getenv("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError("Missing HF_TOKEN environment variable")

@app.route('/')
def index():
    return render_template('Trang_Chu.html')

@app.route('/result')
def result():
    return render_template('Trang_KQ.html')

@app.route('/get_prediction', methods=['GET'])
def get_prediction():
    prediction = session.get('prediction', {'class': 'Chưa có kết quả', 'confidence': '0%'})
    return jsonify(prediction)

@app.route('/predict', methods=['POST'])
def predict():
    if not model:
        return jsonify({'error': 'Mô hình chưa được tải'}), 500
        
    if 'file' not in request.files:
        return jsonify({'error': 'Không có file upload'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Không chọn file'}), 400
    
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    
    try:
        # Lưu file tạm
        file.save(filepath)
        
        # Đọc và chuẩn hóa lại kích thước của ảnh
        img = Image.open(filepath).convert('RGB')
        img = img.resize(IMG_SIZE)
        
        img_array = np.array(img, dtype='float32')
        img_array = np.expand_dims(img_array, axis=0)
        
        # Á dụng tiền xử lí cho mô hình
        processed_img_array = resnet_preprocess(img_array)
    
        # 2. Dự đoán
        raw_predictions = model.predict(processed_img_array)[0]

        # 3. Chuẩn hóa đầu ra
        if raw_predictions.shape == (1,):
            P_malignant = raw_predictions[0]
            
            if P_malignant >= PREDICTION_THRESHOLD:
                predicted_class = 1 # Malignant
                confidence = P_malignant * 100
            else:
                predicted_class = 0 # Benign
                confidence = (1 - P_malignant) * 100

        else:
            return jsonify({'error': f'Lỗi định dạng đầu ra mô hình: {raw_predictions.shape}'}), 500

        # Lưu kết quả tạm thời
        predicted_class_name = class_names[predicted_class]
        
        session['prediction'] = {
            'class': predicted_class_name,
            'confidence': f'{confidence:.2f}%',
            'raw_prob': raw_predictions.tolist()
        }
        
        result = {
            'class': predicted_class_name,
            'confidence': f'{confidence:.2f}%',
            'message': f'Kết quả dự đoán: {predicted_class_name} với độ tin cậy {confidence:.2f}% (Ngưỡng: {PREDICTION_THRESHOLD})'
        }
    
    except Exception as e:
        print(f"Lỗi trong quá trình dự đoán: {e}")
        return jsonify({'error': f'Lỗi xử lý file hoặc dự đoán: {str(e)}'}), 500
        
    finally:
        # Xóa file tạm
        if os.path.exists(filepath):
            os.remove(filepath)
            
    return jsonify(result)

@app.route('/chat', methods=['POST'])
def chat():
    user_message = request.json.get('message')
    if not user_message:
        return jsonify({'error': 'Không có tin nhắn'}), 400
    
    prediction = session.get('prediction', {'class': 'Chưa có kết quả', 'confidence': '0%'})
    
    API_URL = "https://router.huggingface.co/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json"
    }
    
    payload = {
        "model": "meta-llama/Llama-3.2-3B-Instruct:fastest",
        "messages": [
            {
                "role": "system",
                "content": f"Bạn là bác sĩ AI hỗ trợ chẩn đoán ung thư vú. Kết quả dự đoán từ hình ảnh mô học là: {prediction['class']} với độ tin cậy {prediction['confidence']} (Ngưỡng dự đoán: {PREDICTION_THRESHOLD}). Nhiệm vụ của bạn là giải thích ngắn gọn, thân thiện bằng tiếng Việt. Nếu kết quả là 'Ác tính/Ung thư vú', bạn PHẢI nhấn mạnh rằng đây CHỈ là dự đoán sơ bộ và khuyên bệnh nhân ngay lập tức tìm kiếm sự xác nhận từ bác sĩ chuyên khoa hoặc phòng thí nghiệm y tế. Tuyệt đối không đưa ra chẩn đoán chính thức."
            },
            {
                "role": "user",
                "content": user_message
            }
        ],
        "max_tokens": 250, 
        "temperature": 0.7
    }
    
    
    max_attempts = 3
    for attempt in range(max_attempts):
        try:
            response = requests.post(API_URL, headers=headers, json=payload, timeout=30)
            if response.status_code == 200:
                result = response.json()
                ai_reply = result['choices'][0]['message']['content'].strip()
                return jsonify({'reply': ai_reply if ai_reply else 'Xin lỗi, không thể trả lời lúc này.'})
            
            # Xử lí về giới hạn tốc độ
            elif response.status_code == 429:
                if attempt < max_attempts - 1:
                    time.sleep(2 ** (attempt + 1) + 1)
                    continue
                else:
                    return jsonify({'error': 'Vượt quota, vui lòng thử lại sau.'}), 429
            
            else:
                error_text = response.text
                return jsonify({'error': f'Lỗi API: {response.status_code} - {error_text}'}), response.status_code
            
        except requests.exceptions.Timeout:
            if attempt < max_attempts - 1:
                time.sleep(2 ** (attempt + 1) + 1)
                continue
            else:
                return jsonify({'error': 'Timeout kết nối sau nhiều lần thử.'}), 500
        
        except Exception as e:
            return jsonify({'error': f'Lỗi kết nối chung: {str(e)}'}), 500
    
    return jsonify({'error': 'Thử lại thất bại sau 3 lần.'}), 500

if __name__ == '__main__':
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    app.run(debug=True)