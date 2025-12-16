from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import json
import fitz
import easyocr 
from PIL import Image
import cv2
import numpy as np
from datetime import datetime
from werkzeug.utils import secure_filename
import traceback
import ssl
import urllib.request

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
EXTRACTED_FOLDER = 'extracted_templates'
ALLOWED_EXTENSIONS = {'pdf'}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(EXTRACTED_FOLDER, exist_ok=True)
os.makedirs(os.path.join(EXTRACTED_FOLDER, "images"), exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024 


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


class LabReportExtractor:
    def __init__(self):
        """Initialize extractor.

        NOTE: We now use PyMuPDF (fitz) to render PDF pages.
        This does NOT require Poppler or any external system binaries.

        For OCR we use EasyOCR (pure Python, no Tesseract.exe needed).
        """
        # Create SSL context that doesn't verify certificates (fixes macOS SSL issues)
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE
        
        # Install the SSL context globally for urllib
        https_handler = urllib.request.HTTPSHandler(context=ssl_context)
        opener = urllib.request.build_opener(https_handler)
        urllib.request.install_opener(opener)
        
        # Bypass SSL certificate verification for EasyOCR model downloads
        ssl._create_default_https_context = ssl._create_unverified_context
        
        self.reader = easyocr.Reader(['en'], gpu=False)
        
    def preprocess_image(self, image):
        """Preprocess image for better OCR accuracy"""
        try:
            img = np.array(image)
            
            gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
            
            _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            denoised = cv2.fastNlMeansDenoising(thresh, None, 10, 7, 21)
            
            return Image.fromarray(denoised)
        except Exception as e:
            print(f"Preprocessing error: {e}")
            return image
    
    def extract_text_with_layout(self, image):
        """Extract text from image (EasyOCR).

        EasyOCR does not provide Tesseract-style layout dict, so we
        return plain text and an empty layout object.
        """
        try:
            img = np.array(image.convert("RGB"))

            results = self.reader.readtext(img, detail=0, paragraph=True)

            text = "\n".join(results)

            return text, {}
        except Exception as e:
            print(f"OCR error: {e}")
            return "", {}
    
    def parse_lab_report_structure(self, text, ocr_data):
        """Parse extracted text into structured format"""
        lines = text.split('\n')
        
        structured_data = {
            "template_info": {},
            "patient_fields": [],
            "test_sections": [],
            "all_detected_fields": [],
            "raw_text": text,
            "extraction_date": datetime.now().isoformat(),
            "total_lines": len(lines)
        }
        
        current_section = None
        
        for i, line in enumerate(lines):
            line_clean = line.strip()
            if not line_clean:
                continue
                
            line_lower = line_clean.lower()
            
            if ':' in line_clean:
                parts = line_clean.split(':', 1)
                if len(parts) == 2:
                    field_name = parts[0].strip()
                    field_value = parts[1].strip()
                    
                    field_entry = {
                        "field": field_name,
                        "value": field_value,
                        "line_number": i + 1
                    }
                    
                    structured_data["patient_fields"].append(field_entry)
                    structured_data["all_detected_fields"].append(field_entry)
            
            elif len(line_clean.split()) >= 2:
                words = line_clean.split()
                first_word = words[0].lower()
                if any(keyword in first_word for keyword in ['name', 'id', 'age', 'date', 'sex', 'gender', 'ref', 'test']):
                    field_entry = {
                        "field": words[0],
                        "value": ' '.join(words[1:]),
                        "line_number": i + 1
                    }
                    structured_data["all_detected_fields"].append(field_entry)
            
            if line_clean.isupper() and len(line_clean) > 3:
                current_section = line_clean
                structured_data["test_sections"].append({
                    "section_name": current_section,
                    "content": [],
                    "line_number": i + 1
                })
            
            elif current_section and structured_data["test_sections"]:
                structured_data["test_sections"][-1]["content"].append(line_clean)
        
        return structured_data
    
    def extract_template(self, pdf_path, template_number=1, save_images=True):
        """Extract and structure a specific template from PDF"""
        try:
            doc = fitz.open(pdf_path)

            if template_number < 1 or template_number > doc.page_count:
                return None, f"Invalid template_number {template_number}. PDF has {doc.page_count} page(s)."

            page = doc.load_page(template_number - 1)
            pix = page.get_pixmap(dpi=300)

            mode = "RGBA" if pix.alpha else "RGB"
            image = Image.frombytes(mode, [pix.width, pix.height], pix.samples)
            if mode == "RGBA":
                image = image.convert("RGB")

            doc.close()
            
            if save_images:
                image_path = os.path.join(EXTRACTED_FOLDER, "images", f"template_{template_number:02d}.png")
                image.save(image_path)
            
            processed_image = self.preprocess_image(image)
            
            if save_images:
                processed_path = os.path.join(EXTRACTED_FOLDER, "images", f"template_{template_number:02d}_processed.png")
                processed_image.save(processed_path)
            
            text, ocr_data = self.extract_text_with_layout(processed_image)
            
            if not text or len(text.strip()) < 10:
                return None, "No text extracted from image. Check if EasyOCR is installed and the PDF page contains readable text."
            
            structured_data = self.parse_lab_report_structure(text, ocr_data)
            structured_data["template_number"] = template_number
            structured_data["source_pdf"] = os.path.basename(pdf_path)
            
            return structured_data, None
            
        except Exception as e:
            error_msg = f"Error extracting template: {str(e)}\n{traceback.format_exc()}"
            return None, error_msg

@app.route('/extract', methods=['POST'])
def extract_template():
    """Extract lab report template from uploaded PDF"""
    
    if 'file' not in request.files:
        return jsonify({
            "success": False,
            "error": "No file uploaded. Please upload a PDF file."
        }), 400
    
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({
            "success": False,
            "error": "No file selected"
        }), 400
    
    if not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "error": "Invalid file type. Only PDF files are allowed."
        }), 400
    
    template_number = int(request.form.get('template_number', 1))
    save_images = request.form.get('save_images', 'true').lower() == 'true'
    
    try:
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        extractor = LabReportExtractor()
        structured_data, error = extractor.extract_template(
            filepath, 
            template_number=template_number,
            save_images=save_images
        )
        
        try:
            os.remove(filepath)
        except:
            pass
        
        if error:
            return jsonify({
                "success": False,
                "error": error,
                "help": {
                    "note": "This API now uses PyMuPDF (pymupdf) for PDF rendering and EasyOCR for OCR.",
                    "install": "pip install pymupdf easyocr"
                }
            }), 500
        
        return jsonify({
            "success": True,
            "message": f"Successfully extracted template {template_number}",
            "data": structured_data
        }), 200
        
    except Exception as e:
        return jsonify({
            "success": False,
            "error": str(e),
            "traceback": traceback.format_exc()
        }), 500


if __name__ == '__main__':
    
    app.run(debug=True, host='0.0.0.0', port=5001)

