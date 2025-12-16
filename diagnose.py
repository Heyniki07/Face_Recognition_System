import cv2
from pathlib import Path

def diagnose_dataset(dataset_path):
    """Diagnose face detection issues in dataset"""
    
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    print("="*60)
    print("FACE DETECTION DIAGNOSTIC TOOL")
    print("="*60)
    
    total_images = 0
    faces_found = 0
    no_face_images = []
    
    dataset_dir = Path(dataset_path)
    
    for person_folder in dataset_dir.iterdir():
        if not person_folder.is_dir():
            continue
        
        print(f"\n📁 Checking: {person_folder.name}")
        print("-" * 60)
        
        for img_path in person_folder.glob('*'):
            if img_path.suffix.lower() not in ['.jpg', '.jpeg', '.png']:
                continue
            
            total_images += 1
            img = cv2.imread(str(img_path))
            
            if img is None:
                print(f"  ❌ {img_path.name}: Cannot read image!")
                no_face_images.append(str(img_path))
                continue
            
            # Show image info
            h, w = img.shape[:2]
            print(f"  📷 {img_path.name}: {w}x{h} pixels")
            
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            
            # Try multiple detection settings
            settings = [
                ("Default", {"scaleFactor": 1.1, "minNeighbors": 5, "minSize": (30, 30)}),
                ("Sensitive", {"scaleFactor": 1.05, "minNeighbors": 3, "minSize": (20, 20)}),
                ("Relaxed", {"scaleFactor": 1.3, "minNeighbors": 3, "minSize": (50, 50)}),
            ]
            
            face_detected = False
            
            for setting_name, params in settings:
                detected_faces = face_cascade.detectMultiScale(gray, **params)
                
                if len(detected_faces) > 0:
                    faces_found += 1
                    face_detected = True
                    print(f"     ✅ {len(detected_faces)} face(s) detected with {setting_name} settings")
                    
                    # Show face regions
                    for i, (x, y, w, h) in enumerate(detected_faces):
                        print(f"        Face {i+1}: Position({x},{y}), Size({w}x{h})")
                    break
            
            if not face_detected:
                print(f"     ❌ NO FACE DETECTED with any settings!")
                no_face_images.append(str(img_path))
                
                # Show image with window for manual inspection
                cv2.imshow(f"No Face: {img_path.name}", img)
                print(f"     ⚠️  Showing image - press any key to continue...")
                cv2.waitKey(0)
                cv2.destroyAllWindows()
    
    # Summary
    print("\n" + "="*60)
    print("DIAGNOSTIC SUMMARY")
    print("="*60)
    print(f"Total images checked: {total_images}")
    print(f"Images with faces: {faces_found}")
    print(f"Images without faces: {len(no_face_images)}")
    print(f"Success rate: {(faces_found/total_images*100) if total_images > 0 else 0:.1f}%")
    
    if no_face_images:
        print("\n⚠️  PROBLEMATIC IMAGES:")
        for img_path in no_face_images:
            print(f"  - {img_path}")
        print("\n💡 SOLUTIONS:")
        print("  1. Replace these images with clearer photos")
        print("  2. Ensure faces are clearly visible and front-facing")
        print("  3. Check if images are too dark, blurry, or faces too small")
        print("  4. Images should be at least 200x200 pixels with visible face")
    
    return faces_found > 0

# Run diagnostic
if __name__ == "__main__":
    # Change this to your dataset path
    diagnose_dataset("dataset_extracted")  # or "dataset" or "dataset.zip"