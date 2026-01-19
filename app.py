from flask import Flask, request, jsonify, render_template_string
import os
import sys
import numpy as np
from PIL import Image
import io
import base64

# 添加当前目录到系统路径以导入其他模块
sys.path.append('/workspace')

app = Flask(__name__)

# HTML模板 - 简单的前端界面
HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Image Processing Tool</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; }
        .container { max-width: 800px; margin: 0 auto; }
        .upload-area { border: 2px dashed #ccc; padding: 20px; text-align: center; margin: 20px 0; }
        .result-image { margin-top: 20px; }
        button { padding: 10px 20px; margin: 5px; background-color: #4CAF50; color: white; border: none; cursor: pointer; }
        button:hover { background-color: #45a049; }
        select { padding: 10px; margin: 5px; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Image Processing Tool</h1>
        
        <div class="upload-area">
            <input type="file" id="imageInput" accept="image/*">
            <p>Select an image to process</p>
        </div>
        
        <div>
            <select id="processType">
                <option value="denoise">Denoise</option>
                <option value="histogram_eq">Histogram Equalization</option>
                <option value="brightness">Brightness Adjustment</option>
                <option value="despeckle">Despeckle</option>
            </select>
            <button onclick="processImage()">Process Image</button>
        </div>
        
        <div id="result" class="result-image"></div>
    </div>

    <script>
        async function processImage() {
            const fileInput = document.getElementById('imageInput');
            const processType = document.getElementById('processType').value;
            
            if (!fileInput.files[0]) {
                alert('Please select an image file');
                return;
            }
            
            const formData = new FormData();
            formData.append('image', fileInput.files[0]);
            formData.append('operation', processType);
            
            try {
                const response = await fetch('/process', {
                    method: 'POST',
                    body: formData
                });
                
                const data = await response.json();
                
                if (data.success) {
                    document.getElementById('result').innerHTML = `
                        <h3>Original Image:</h3>
                        <img src="${data.original_image}" style="max-width: 100%; height: auto;">
                        <h3>Processed Image:</h3>
                        <img src="${data.processed_image}" style="max-width: 100%; height: auto;">
                    `;
                } else {
                    alert('Error: ' + data.error);
                }
            } catch (error) {
                console.error('Error:', error);
                alert('An error occurred while processing the image.');
            }
        }
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/process', methods=['POST'])
def process_image():
    if 'image' not in request.files:
        return jsonify({'success': False, 'error': 'No image provided'})
    
    file = request.files['image']
    operation = request.form.get('operation', 'denoise')
    
    try:
        # 读取上传的图像
        img_bytes = file.read()
        original_pil = Image.open(io.BytesIO(img_bytes))
        original_array = np.array(original_pil)
        
        # 根据操作类型处理图像
        processed_array = None
        
        if operation == 'denoise':
            # 这里调用您的去噪函数
            processed_array = simple_denoise(original_array)
        elif operation == 'histogram_eq':
            # 直方图均衡化
            processed_array = histogram_equalization(original_array)
        elif operation == 'brightness':
            # 亮度调整
            processed_array = adjust_brightness(original_array)
        elif operation == 'despeckle':
            # 去斑点
            processed_array = despeckle_image(original_array)
        else:
            processed_array = original_array  # 默认返回原图
        
        # 将处理后的图像转为base64编码
        processed_pil = Image.fromarray(processed_array.astype(np.uint8))
        processed_buffer = io.BytesIO()
        processed_pil.save(processed_buffer, format='PNG')
        processed_base64 = base64.b64encode(processed_buffer.getvalue()).decode()
        
        # 将原始图像也转为base64编码
        original_buffer = io.BytesIO()
        original_pil.save(original_buffer, format='PNG')
        original_base64 = base64.b64encode(original_buffer.getvalue()).decode()
        
        return jsonify({
            'success': True,
            'original_image': f'data:image/png;base64,{original_base64}',
            'processed_image': f'data:image/png;base64,{processed_base64}'
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

def simple_denoise(image_array):
    """简单去噪函数（作为示例）"""
    # 这里您可以导入并使用您项目中的实际去噪函数
    # 作为示例，我们使用一个简单的均值滤波
    import cv2
    
    # 如果是彩色图像，转换为灰度
    if len(image_array.shape) == 3:
        gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_array
    
    # 应用高斯模糊进行简单去噪
    denoised = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 如果原图是彩色的，重新添加颜色通道
    if len(image_array.shape) == 3:
        result = np.stack([denoised, denoised, denoised], axis=-1)
    else:
        result = denoised
    
    return result

def histogram_equalization(image_array):
    """直方图均衡化"""
    import cv2
    
    if len(image_array.shape) == 3:
        # 彩色图像：转换到YUV色彩空间，只对Y通道进行直方图均衡化
        yuv = cv2.cvtColor(image_array, cv2.COLOR_RGB2YUV)
        yuv[:,:,0] = cv2.equalizeHist(yuv[:,:,0])
        result = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
    else:
        # 灰度图像
        result = cv2.equalizeHist(image_array)
    
    return result

def adjust_brightness(image_array):
    """调整亮度"""
    import cv2
    
    # 增加亮度值
    hsv = cv2.cvtColor(image_array, cv2.COLOR_RGB2HSV)
    h, s, v = cv2.split(hsv)
    
    # 增加V通道的值来提高亮度
    v = cv2.add(v, 30)
    final_hsv = cv2.merge((h, s, v))
    
    result = cv2.cvtColor(final_hsv, cv2.COLOR_HSV2RGB)
    return result

def despeckle_image(image_array):
    """去斑点处理"""
    import cv2
    
    # 使用中值滤波去除斑点噪声
    if len(image_array.shape) == 3:
        result = cv2.medianBlur(image_array, 5)
    else:
        result = cv2.medianBlur(image_array, 5)
    
    return result

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)