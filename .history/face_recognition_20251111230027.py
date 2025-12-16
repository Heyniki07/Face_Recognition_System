import cv2
import numpy as np
from pathlib import Path
import pickle
from sklearn.model_selection import train_test_split
import shutil
import zipfile
from collections import defaultdict

class FaceRecognitionSystem:
    def __init__(self, dataset_source):
        """
        Args:
            dataset_source: Path to dataset folder OR zip file
        """
        self.dataset_path = self._extract_if_zip(dataset_source)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.label_dict = {}
        
    def _extract_if_zip(self, source):
        """Extract zip file if needed"""
        if str(source).endswith('.zip'):
            print(f"Extracting {source}...")
            extract_path = Path("dataset_extracted")
            extract_path.mkdir(exist_ok=True)
            
            with zipfile.ZipFile(source, 'r') as zip_ref:
                zip_ref.extractall(extract_path)
            
            # Find the actual dataset folder (handle nested structures)
            subdirs = [d for d in extract_path.iterdir() if d.is_dir()]
            if len(subdirs) == 1:
                return str(subdirs[0])
            return str(extract_path)
        return str(source)
    
    def split_dataset(self, test_size=0.2):
        """Split dataset into train/test sets"""
        print("Splitting dataset...")
        dataset_dir = Path(self.dataset_path)
        train_dir, test_dir = Path("dataset_train"), Path("dataset_test")
        train_dir.mkdir(exist_ok=True)
        test_dir.mkdir(exist_ok=True)
        
        stats = {'train': 0, 'test': 0}
        
        for person_folder in dataset_dir.iterdir():
            if not person_folder.is_dir() or person_folder.name.startswith('dataset_'):
                continue
            
            images = [p for p in person_folder.glob('*') 
                     if p.suffix.lower() in ['.jpg', '.jpeg', '.png']]
            
            if len(images) < 2:
                train_imgs, test_imgs = images, []
            else:
                train_imgs, test_imgs = train_test_split(images, test_size=test_size, random_state=42)
            
            # Copy files
            for img in train_imgs:
                (train_dir / person_folder.name).mkdir(exist_ok=True)
                shutil.copy2(img, train_dir / person_folder.name / img.name)
                stats['train'] += 1
            
            for img in test_imgs:
                (test_dir / person_folder.name).mkdir(exist_ok=True)
                shutil.copy2(img, test_dir / person_folder.name / img.name)
                stats['test'] += 1
            
            print(f"{person_folder.name}: {len(train_imgs)} train, {len(test_imgs)} test")
        
        total = stats['train'] + stats['test']
        print(f"\nTotal: {total} | Train: {stats['train']} | Test: {stats['test']}")
        return str(train_dir), str(test_dir)
    
    def _load_faces(self, data_path):
        """Load and process faces from dataset"""
        faces, labels = [], []
        label_id = 0
        
        for person_folder in Path(data_path).iterdir():
            if not person_folder.is_dir():
                continue
            
            self.label_dict[label_id] = person_folder.name
            
            for img_path in person_folder.glob('*'):
                if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                    continue
                
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                detected = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
                
                for (x, y, w, h) in detected:
                    face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
                    faces.append(face)
                    labels.append(label_id)
            
            label_id += 1
        
        return faces, labels
    
    def train(self, train_path=None):
        """Train the model"""
        print("Training model...")
        faces, labels = self._load_faces(train_path or self.dataset_path)
        
        if not faces:
            print("Error: No faces found!")
            return False
        
        self.recognizer.train(faces, np.array(labels))
        self.recognizer.save('face_model.yml')
        
        with open('face_labels.pkl', 'wb') as f:
            pickle.dump(self.label_dict, f)
        
        print(f"Training complete! Trained on {len(faces)} faces")
        return True
    
    def load(self):
        """Load trained model"""
        try:
            self.recognizer.read('face_model.yml')
            with open('face_labels.pkl', 'rb') as f:
                self.label_dict = pickle.load(f)
            print("Model loaded!")
            return True
        except Exception as e:
            print(f"Error loading: {e}")
            return False
    
    def test(self, test_path):
        """Test model and return metrics"""
        print("\nTesting model...")
        correct, total = 0, 0
        per_person = defaultdict(lambda: {'correct': 0, 'total': 0})
        
        for person_folder in Path(test_path).iterdir():
            if not person_folder.is_dir():
                continue
            
            true_name = person_folder.name
            
            for img_path in person_folder.glob('*'):
                if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                    continue
                
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
                
                if len(faces) == 0:
                    continue
                
                x, y, w, h = faces[0]
                face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
                label_id, confidence = self.recognizer.predict(face)
                pred_name = self.label_dict.get(label_id, "Unknown")
                
                total += 1
                per_person[true_name]['total'] += 1
                
                if pred_name == true_name and confidence < 80:
                    correct += 1
                    per_person[true_name]['correct'] += 1
                    print(f"✓ {img_path.name}: {pred_name} ({100-confidence:.1f}%)")
                else:
                    print(f"✗ {img_path.name}: Got {pred_name}, expected {true_name}")
        
        accuracy = (correct / total * 100) if total > 0 else 0
        print(f"\n{'='*50}")
        print(f"Accuracy: {accuracy:.2f}% ({correct}/{total})")
        print(f"\nPer-person accuracy:")
        for person, stats in per_person.items():
            acc = (stats['correct'] / stats['total'] * 100) if stats['total'] > 0 else 0
            print(f"  {person}: {acc:.2f}%")
        
        return {'accuracy': accuracy, 'correct': correct, 'total': total}
    
    def recognize(self, frame):
        """Recognize faces in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        
        for (x, y, w, h) in faces:
            face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
            label_id, confidence = self.recognizer.predict(face)
            
            if confidence < 80:
                name = self.label_dict.get(label_id, "Unknown")
                text = f"{name} ({100-confidence:.1f}%)"
                color = (0, 255, 0)
            else:
                text = "Unknown"
                color = (0, 0, 255)
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        return frame
    
    def verify(self, frame, claimed_name):
        """Verify identity"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        
        if len(faces) == 0:
            return False, 0, "No face detected"
        if len(faces) > 1:
            return False, 0, "Multiple faces detected"
        
        x, y, w, h = faces[0]
        face = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
        label_id, confidence = self.recognizer.predict(face)
        pred_name = self.label_dict.get(label_id, "Unknown")
        
        if pred_name == claimed_name and confidence < 80:
            return True, 100-confidence, f"Verified: {claimed_name}"
        return False, 100-confidence, f"Mismatch: detected {pred_name}"
    
    def live_recognition(self):
        """Real-time webcam recognition"""
        cap = cv2.VideoCapture(0)
        print("Press 'q' to quit")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = self.recognize(frame)
            cv2.imshow('Face Recognition', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()


# ========== USAGE ==========
if __name__ == "__main__":
    # Works with both zip files and folders!
    system = FaceRecognitionSystem("dataset_extracted\dataset\dataset_faces")  # or "dataset" folder
    
    # Split dataset
    train_path, test_path = system.split_dataset(test_size=0.2)
    
    # Train
    system.train(train_path)
    
    # Load and test
    system.load()
    results = system.test(test_path)
    
    # Optional: Live recognition
    system.live_recognition()
    
    # Optional: Verify identity from image
    # img = cv2.imread("test.jpg")
    # verified, conf, msg = system.verify(img, "PersonName")
    # print(msg)