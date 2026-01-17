import cv2
import pytesseract
import pandas as pd
import csv
import re
import os
import uuid
import hashlib
from datetime import datetime
from pdf2image import convert_from_path
from PIL import Image

# ---------- CONFIGURATION ----------
TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

# ---------- IMAGE PREPROCESSING ----------
def preprocess_image(image_path):
    """Preprocess image for better OCR results"""
    try:
        image = cv2.imread(image_path)
        if image is None:
            print(f"❌ Error: Could not read image {image_path}")
            return None
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)[1]
        return thresh
    except Exception as e:
        print(f"❌ Error preprocessing image: {e}")
        return None

# ---------- OCR EXTRACTION ----------
def ocr_from_image(image_path):
    """Extract text from image using OCR"""
    try:
        processed = preprocess_image(image_path)
        if processed is None:
            return ""
        
        text = pytesseract.image_to_string(processed, config="--oem 3 --psm 6")
        return text
    except Exception as e:
        print(f"❌ Error extracting text from image: {e}")
        return ""

def ocr_from_pdf(pdf_path):
    """Extract text from PDF"""
    try:
        pages = convert_from_path(pdf_path, dpi=300)
        all_text = []
        
        for i, page in enumerate(pages):
            img_path = f"temp_page_{i}.png"
            page.save(img_path, "PNG")
            text = ocr_from_image(img_path)
            all_text.append(text)
            os.remove(img_path)
        
        return "\n".join(all_text)
    except Exception as e:
        print(f"❌ Error extracting text from PDF: {e}")
        return ""

# ---------- VOTER INFO PARSING ----------
def cleanup_name(raw):
    """Normalize name from OCR"""
    if not raw:
        return ""
    
    r = raw.strip()
    r = re.sub(r"[_\|\~\@#\$%\^&\*\(\)]+", " ", r)
    r = re.sub(r"[,]+", " ", r)
    r = re.sub(r"\s{2,}", " ", r).strip()
    
    return " ".join([p.capitalize() for p in r.split() if p])

def cleanup_address(addr):
    """Normalize address from OCR"""
    if not addr:
        return ""
    
    a = addr.strip()
    a = re.sub(r"\s{2,}", " ", a)
    a = re.sub(r"\b(?:har|haf|hah|hr)\b$", "", a, flags=re.IGNORECASE).strip(", ")
    return a

def parse_voter_info(text):
    """
    Extract voter details from OCR text.
    Returns a dictionary with keys: voters_id, name, father_name, date_of_birth, photo_id, address
    """
    info = {
        "voters_id": "",
        "name": "",
        "father_name": "",
        "date_of_birth": "",
        "photo_id": "",
        "address": ""
    }

    if not text:
        return info

    # Normalize whitespace and remove common OCR artifacts
    s = text.replace("\n", " ").replace("\r", " ")
    s = s.replace("Â¢", "").replace("â€”", "-").replace("�", "")
    s = re.sub(r"[ \t]{2,}", " ", s).strip()

    # ---------- Voter ID (EPIC/ENTITY) ----------
    m = re.search(r"(?:EPIC|ENTITY|Voter\s*ID)[\s:.\-]*([A-Za-z0-9\-/]+)", s, re.IGNORECASE)
    if m:
        voters_id = m.group(1).strip()
        if voters_id and voters_id.upper() not in ["EPIC", "ENTITY", "VOTER", "ID"]:
            info["voters_id"] = voters_id

    # ---------- Date of Birth ----------
    m = re.search(r"(?:Date\s*of\s*Birth|DOB|D\.O\.B)\s*[:\.\s-]*(\d{1,2}/\d{1,2}/\d{4})", s, re.IGNORECASE)
    if m:
        info["date_of_birth"] = m.group(1).strip()
    else:
        # Try alternate date format
        m = re.search(r"(\d{1,2}/\d{1,2}/\d{4})", s)
        if m:
            info["date_of_birth"] = m.group(1).strip()

    # ---------- Photo ID (Optional - extracted from document if present) ----------
    m = re.search(r"(?:Photo\s*ID|Photo|ID\s*Photo)\s*[:\.\s-]*([A-Za-z0-9\-/]+)", s, re.IGNORECASE)
    if m:
        photo_id = m.group(1).strip()
        if photo_id and photo_id.upper() not in ["PHOTO", "ID"]:
            info["photo_id"] = photo_id
    # If not found in OCR, photo_id remains empty (optional)

    # ---------- Father Name (take last occurrence if multiple) ----------
    father_matches = re.findall(r"(?:Father(?:'s)?\s*Name|FATHER'S NAME|FATHER NAME)\s*[:\.\s-]*([A-Z ,.'-]+)", s, re.IGNORECASE)
    if father_matches:
        # pick the last meaningful match
        raw = father_matches[-1].strip(" ,.-")
        info["father_name"] = cleanup_name(raw)

    # ---------- Name (try several patterns) ----------
    # 1) explicit NAME: ...
    m = re.search(r"(?:Name|Voter Name|NAME)\s*[:\.\s-]*([A-Z ,.'-]{2,})", s, re.IGNORECASE)
    if m:
        raw = m.group(1).strip(" ,-.")
        info["name"] = cleanup_name(raw)
    else:
        # 2) attempt to extract a leading uppercase token sequence before father's name or DOB
        # Find sequence of uppercase words (possibly concatenated) at start
        m2 = re.search(r"([A-Z][A-Z\s]{3,}[A-Z])", s)
        if m2:
            candidate = m2.group(1).strip()
            # if candidate contains FATHER or EPIC then skip
            if not re.search(r"FATHER|EPIC|ADDRESS|DOB|DATE", candidate, re.IGNORECASE):
                info["name"] = cleanup_name(candidate)

    # ---------- Address ----------
    m = re.search(r"(?:Address|ADDRESS)\s*[:\.\s-]*(.+?)(?:,\s*(?:EPIC|DOB|DATE|FATHER|NAME)|$)", s, re.IGNORECASE)
    if m:
        addr = m.group(1).strip(" ,.-")
        info["address"] = cleanup_address(addr)
    else:
        # fallback: if string contains a zipcode-like pattern, grab surrounding text
        m2 = re.search(r"([0-9]{1,6}[^$]{0,80})$", s)
        if m2:
            info["address"] = cleanup_address(m2.group(1).strip(" ,.-"))

    return info

# ---------- MAIN PROCESSING ----------
def generate_unique_photo_id(input_file):
    """Generate a unique ID for the photo (based on file hash)"""
    try:
        with open(input_file, 'rb') as f:
            file_hash = hashlib.md5(f.read()).hexdigest()
        return f"PHOTO_{file_hash[:12].upper()}"
    except:
        return str(uuid.uuid4())[:12].upper()

def save_photo_mapping(photo_id, input_file, mapping_file="photo_id_mapping.csv"):
    """Save photo ID to image file mapping for database purposes (optional)"""
    try:
        file_exists = os.path.exists(mapping_file)
        with open(mapping_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(["photo_id", "image_file", "timestamp"])
            writer.writerow([photo_id, os.path.abspath(input_file), datetime.now().isoformat()])
    except Exception as e:
        print(f"⚠️ Warning: Could not save photo mapping: {e}")

def extract_voter_data(input_file, output_csv):
    """Main function to process image/PDF and extract voter data"""
    
    # Check if file exists
    if not os.path.exists(input_file):
        print(f"❌ Error: File '{input_file}' not found!")
        return False
    
    print(f"📄 Processing: {input_file}")
    
    # Generate unique photo ID
    generated_photo_id = generate_unique_photo_id(input_file)
    
    # Extract text based on file type
    if input_file.lower().endswith(".pdf"):
        text = ocr_from_pdf(input_file)
    elif input_file.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
        text = ocr_from_image(input_file)
    else:
        print("❌ Error: Unsupported file format. Use PDF or image (PNG, JPG, etc.)")
        return False
    
    if not text.strip():
        print("❌ Error: No text could be extracted from the image/PDF")
        return False
    
    # Parse voter information
    voter_info = parse_voter_info(text)
    
    # If photo_id is not extracted from OCR, use generated ID
    if not voter_info.get("photo_id"):
        voter_info["photo_id"] = generated_photo_id
        save_photo_mapping(generated_photo_id, input_file)
    else:
        # If extracted from OCR, also save mapping
        save_photo_mapping(voter_info["photo_id"], input_file)
    
    # Save to CSV
    try:
        with open(output_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["voters_id", "name", "father_name", "date_of_birth", "photo_id", "address"])
            writer.writerow([
                voter_info.get("voters_id", ""),
                voter_info.get("name", ""),
                voter_info.get("father_name", ""),
                voter_info.get("date_of_birth", ""),
                voter_info.get("photo_id", ""),
                voter_info.get("address", "")
            ])
        
        print(f"✅ Data saved to {output_csv}")
        print("\n📋 Extracted Information:")
        print(f"   Voters ID: {voter_info['voters_id']}")
        print(f"   Name: {voter_info['name']}")
        print(f"   Father Name: {voter_info['father_name']}")
        print(f"   Date of Birth: {voter_info['date_of_birth']}")
        print(f"   Photo ID: {voter_info['photo_id']}")
        print(f"   Address: {voter_info['address']}")
        return True
    except Exception as e:
        print(f"❌ Error saving to CSV: {e}")
        return False

# ---------- RUN ----------
if __name__ == "__main__":
    input_file = "input.pdf"      # Change to your image/PDF
    output_csv = "datasheet.csv"

    extract_voter_data(input_file, output_csv)