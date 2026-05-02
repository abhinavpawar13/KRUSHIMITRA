import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import json
import os

class LocalLeafAnalyzer:
    def __init__(self, model_path='tomato_disease_model.h5', label_mapping_path='label_mapping.json'):
        """Initialize with pre-trained model from Colab"""
        # Check if model files exist
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file '{model_path}' not found. Please download it from Colab training.")
        
        if not os.path.exists(label_mapping_path):
            raise FileNotFoundError(f"Label mapping file '{label_mapping_path}' not found. Please download it from Colab training.")
        
        print("Loading pre-trained model...")
        # Load trained model
        self.model = keras.models.load_model(model_path)
        print("✅ Model loaded successfully!")
        
        # Load label mapping
        with open(label_mapping_path, 'r') as f:
            self.label_mapping = json.load(f)
        print("✅ Label mapping loaded successfully!")
        
        self.img_size = (224, 224)
        print(f"📊 Model expects input size: {self.img_size}")
        print(f"🏷️  Available classes: {list(self.label_mapping.values())}")
    
    def get_disease_level(self, infection_percentage):
        """Categorize disease level based on infection percentage"""
        print(f"[v3] Debug - Infection percentage: {infection_percentage:.2f}%")
        
        if infection_percentage < 20:
            level = "Mild"
            color = (0, 255, 255)  # Yellow
        elif infection_percentage < 50:
            level = "Moderate" 
            color = (0, 165, 255)  # Orange
        else:
            level = "Severe"
            color = (0, 0, 255)  # Red
            
        print(f"[v3] Debug - Disease level: {level}")
        return level, color

    def preprocess_image(self, image):
        """Preprocess image for model prediction"""
        img_resized = cv2.resize(image, self.img_size)
        img_normalized = img_resized.astype('float32') / 255.0
        img_batch = np.expand_dims(img_normalized, axis=0)
        return img_batch
    
    def detect_leaf_mask(self, image):
        """Create mask to isolate leaf from background"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # ✅ Widened green range for DroidCam lighting
        lower_green = np.array([20, 20, 20])
        upper_green = np.array([100, 255, 255])
        
        mask = cv2.inRange(hsv, lower_green, upper_green)
        
        kernel = np.ones((7, 7), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            mask = np.zeros_like(mask)
            cv2.fillPoly(mask, [largest_contour], 255)
        
        return mask
    
    def detect_disease_spots(self, image, leaf_mask):
        """Detect diseased spots on the leaf"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        lower_brown = np.array([5, 50, 20])
        upper_brown = np.array([25, 255, 120])
        brown_mask = cv2.inRange(hsv, lower_brown, upper_brown)
        
        lower_dark_brown = np.array([0, 30, 0])
        upper_dark_brown = np.array([20, 255, 80])
        dark_brown_mask = cv2.inRange(hsv, lower_dark_brown, upper_dark_brown)
        
        lower_black = np.array([0, 0, 0])
        upper_black = np.array([180, 255, 50])
        black_mask = cv2.inRange(hsv, lower_black, upper_black)
        
        _, dark_mask_gray = cv2.threshold(gray, 60, 255, cv2.THRESH_BINARY_INV)
        
        disease_mask = cv2.bitwise_or(brown_mask, dark_brown_mask)
        disease_mask = cv2.bitwise_or(disease_mask, black_mask)
        disease_mask = cv2.bitwise_or(disease_mask, dark_mask_gray)
        
        disease_mask = cv2.bitwise_and(disease_mask, leaf_mask)
        
        kernel_small = np.ones((3, 3), np.uint8)
        kernel_medium = np.ones((5, 5), np.uint8)
        
        disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_OPEN, kernel_small)
        disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_CLOSE, kernel_medium)
        disease_mask = cv2.morphologyEx(disease_mask, cv2.MORPH_OPEN, kernel_small)
        
        disease_pixels = np.sum(disease_mask > 0)
        print(f"[v3] Debug - Disease pixels detected: {disease_pixels}")
        
        return disease_mask
    
    def calculate_infection_percentage(self, leaf_mask, disease_mask, image):
        """Calculate infected area as (red-marked area / total leaf area)"""
        leaf_area = np.sum(leaf_mask > 0)
        infected_area = np.sum(disease_mask > 0)

        print(f"[v3] Debug - Total leaf area (pixels): {leaf_area}")
        print(f"[v3] Debug - Raw infected area (pixels): {infected_area}")

        if leaf_area == 0:
            print("[v3] Debug - No leaf detected, infection = 0%")
            return 0, leaf_area, infected_area

        if infected_area < 50:
            print("[v3] Debug - Very tiny spots, ignoring as noise")
            return 0, leaf_area, 0

        infection_percentage = (infected_area / leaf_area) * 100
        infection_percentage = min(infection_percentage, 100.0)

        print(f"[v3] Debug - Final infection percentage (red area): {infection_percentage:.2f}%")

        return infection_percentage, leaf_area, infected_area
    
    def draw_bounding_boxes(self, image, disease_mask):
        """Draw red outlines around detected spots"""
        contours, _ = cv2.findContours(disease_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        result_image = image.copy()
        spot_count = 0
        largest_contour = None
        largest_area = 0
        
        valid_contours = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > 20:
                valid_contours.append(contour)
                if area > largest_area:
                    largest_area = area
                    largest_contour = contour
        
        for i, contour in enumerate(valid_contours):
            cv2.drawContours(result_image, [contour], -1, (0, 0, 255), 2)
            spot_count += 1
        
        return result_image, spot_count
    
    def analyze_frame(self, frame):
        """Analyze a single frame"""
        processed_frame = self.preprocess_image(frame)
        prediction = self.model.predict(processed_frame, verbose=0)
        predicted_class_idx = np.argmax(prediction)
        predicted_class = self.label_mapping[str(predicted_class_idx)]
        confidence = prediction[0][predicted_class_idx]
        
        leaf_mask = self.detect_leaf_mask(frame)
        disease_mask = self.detect_disease_spots(frame, leaf_mask)
        
        infection_percentage, leaf_area, infected_area = self.calculate_infection_percentage(leaf_mask, disease_mask, frame)
        disease_level, level_color = self.get_disease_level(infection_percentage)
        
        result_frame, spot_count = self.draw_bounding_boxes(frame, disease_mask)
        
        return {
            'frame': result_frame,
            'predicted_class': predicted_class,
            'confidence': confidence,
            'infection_percentage': infection_percentage,
            'disease_level': disease_level,
            'level_color': level_color,
            'spot_count': spot_count,
            'leaf_area': leaf_area,
            'infected_area': infected_area,
            'leaf_mask': leaf_mask,
            'disease_mask': disease_mask
        }

    def start_camera_detection(self):
        """Start real-time camera detection (fixed to DroidCam index 1)"""
        camera_index = 1  # Force DroidCam
        
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print("❌ Error: Could not open camera at index 1 (DroidCam)")
            return
        
        print("🎥 Starting real-time leaf disease detection (DroidCam)...")
        print("📋 Controls: q=quit, s=save, m=toggle masks, h=help")
        
        show_masks = False
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Error: Could not read frame")
                break
            
            results = self.analyze_frame(frame)
            result_frame = results['frame']
            
            healthy_percentage = 100 - results['infection_percentage']
            
            info_text = [
                f"Disease: {results['predicted_class']} ({results['confidence']:.1%})",
                f"Infected Area: {results['infection_percentage']:.1f}%",
                f"Healthy Area: {healthy_percentage:.1f}%",
                f"Disease Level: {results['disease_level']}",
                f"Spots Detected: {results['spot_count']}",
            ]
            
            overlay = result_frame.copy()
            cv2.rectangle(overlay, (5, 5), (520, 150), (0, 0, 0), -1)
            result_frame = cv2.addWeighted(result_frame, 0.7, overlay, 0.3, 0)
            
            y_offset = 25
            for i, text in enumerate(info_text):
                color = results['level_color'] if "Disease Level" in text else (255, 255, 255)
                cv2.putText(result_frame, text, (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                y_offset += 22
            
            if show_masks:
                mask_vis = np.zeros_like(frame)
                mask_vis[:, :, 1] = results['leaf_mask']
                mask_vis[:, :, 2] = results['disease_mask']
                result_frame = cv2.addWeighted(result_frame, 0.7, mask_vis, 0.3, 0)
            
            cv2.imshow('🍃 Tomato Leaf Disease Detection', result_frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                filename = f'detected_leaf_{np.random.randint(1000, 9999)}.jpg'
                cv2.imwrite(filename, result_frame)
                print(f"💾 Frame saved as {filename}")
            elif key == ord('m'):
                show_masks = not show_masks
                print(f"👁️  Mask overlay: {'ON' if show_masks else 'OFF'}")
        
        cap.release()
        cv2.destroyAllWindows()
        print("👋 Detection stopped")

# Run real-time detection
if __name__ == "__main__":
    try:
        print("🚀 Initializing Enhanced Tomato Leaf Disease Analyzer...")
        analyzer = LocalLeafAnalyzer()
        analyzer.start_camera_detection()
    except FileNotFoundError as e:
        print(f"❌ {e}")
        print("\n📝 Instructions:")
        print("1. Train your model in Colab")
        print("2. Download 'tomato_disease_model.h5' and 'label_mapping.json'")
        print("3. Place these files in the same folder as this script")
        print("4. Run this script again")
    except Exception as e:
        print(f"❌ Error: {e}")
