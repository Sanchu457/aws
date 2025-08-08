import boto3
import time
from PIL import Image, ImageDraw, ImageFont
import os

# AWS Configuration
AWS_ACCESS_KEY_ID = ''
AWS_SECRET_ACCESS_KEY = ''
AWS_REGION = 'ap-south-1'

# Initialize Rekognition client with credentials
rekognition = boto3.client(
    'rekognition',
    aws_access_key_id=AWS_ACCESS_KEY_ID,
    aws_secret_access_key=AWS_SECRET_ACCESS_KEY,
    region_name=AWS_REGION
)

# Constants
IMAGE_NAME = 'istockphoto-1824822029-1024x1024.jpg'

# Enhanced sunglasses detection keywords
sunglasses_keywords = [
    'glasses', 'sunglasses', 'accessories', 'blacksunglasses', 
    'eyewear', 'aviator', 'rayban', 'fashion', 'shades',
    'eyeglasses', 'spectacles', 'goggles'
]

# Function to detect faces and eyeglasses
def detect_eyeglasses_in_faces(image_path):
    try:
        with open(image_path, 'rb') as image_file:
            image_bytes = image_file.read()
        
        # Use detect_faces to find eyeglasses
        response = rekognition.detect_faces(
            Image={'Bytes': image_bytes},
            Attributes=['ALL']  # This includes eyeglasses detection
        )
        
        print(f"Face detection results for {IMAGE_NAME}:")
        print(f"Found {len(response['FaceDetails'])} face(s)")
        
        for i, face in enumerate(response['FaceDetails']):
            print(f"\nFace {i+1}:")
            print(f"Age range: {face['AgeRange']['Low']}-{face['AgeRange']['High']}")
            print(f"Gender: {face['Gender']['Value']} (confidence: {face['Gender']['Confidence']:.2f}%)")
            print(f"Eyeglasses: {face['Eyeglasses']['Value']} (confidence: {face['Eyeglasses']['Confidence']:.2f}%)")
            print(f"Sunglasses: {face['Sunglasses']['Value']} (confidence: {face['Sunglasses']['Confidence']:.2f}%)")
            
            # Bounding box information
            bbox = face['BoundingBox']
            print(f"Face location - Left: {bbox['Left']:.3f}, Top: {bbox['Top']:.3f}, Width: {bbox['Width']:.3f}, Height: {bbox['Height']:.3f}")
        
        return response['FaceDetails']
    
    except FileNotFoundError:
        print(f"Error: Image file '{image_path}' not found.")
        print("Please make sure the image is in the current directory.")
        return []
    except Exception as e:
        print(f"Error during detection: {str(e)}")
        return []

# Function to detect labels (objects) in the image
def detect_labels(image_path):
    try:
        with open(image_path, 'rb') as image_file:
            image_bytes = image_file.read()
        
        response = rekognition.detect_labels(
            Image={'Bytes': image_bytes},
            MaxLabels=50,  # Increased from 20 to catch more objects
            MinConfidence=50  # Lowered from 70 to catch smaller/partial frames
        )
        
        print(f"\nLabel detection results for {IMAGE_NAME}:")
        
        # Enhanced filtering using sunglasses_keywords
        sunglasses_found = []
        for label in response['Labels']:
            label_name = label['Name'].lower()
            
            # Check if label contains any sunglasses-related keywords
            is_sunglasses_related = any(keyword in label_name for keyword in sunglasses_keywords)
            
            if is_sunglasses_related:
                sunglasses_found.append(label)
                print(f"🕶️  SUNGLASSES DETECTED: {label['Name']} (confidence: {label['Confidence']:.2f}%)")
            else:
                print(f"Label: {label['Name']} (confidence: {label['Confidence']:.2f}%)")
                
            if label['Instances']:
                for instance in label['Instances']:
                    bbox = instance['BoundingBox']
                    print(f"  Instance - Left: {bbox['Left']:.3f}, Top: {bbox['Top']:.3f}, Width: {bbox['Width']:.3f}, Height: {bbox['Height']:.3f}")
        
        print(f"\n📊 Total sunglasses-related items found: {len(sunglasses_found)}")
        
        return response['Labels']
    
    except Exception as e:
        print(f"Error during label detection: {str(e)}")
        return []

# Function to draw bounding boxes on image
def draw_bounding_boxes(image_path, labels, output_path='output_with_boxes.jpg'):
    try:
        # Open the original image
        img = Image.open(image_path)
        draw = ImageDraw.Draw(img)
        
        # Get image dimensions
        img_width, img_height = img.size
        
        # Try to use a font, fallback to default if not available
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = ImageFont.load_default()
        
        # Enhanced colors for different types of sunglasses
        colors = {
            'glasses': 'red',
            'sunglasses': 'blue',
            'accessories': 'green',
            'eyewear': 'orange',
            'blacksunglasses': 'purple',
            'aviator': 'cyan',
            'rayban': 'magenta',
            'fashion': 'yellow',
            'shades': 'pink',
            'eyeglasses': 'lime',
            'spectacles': 'brown',
            'goggles': 'gray'
        }
        
        frames_detected = 0
        
        # Enhanced detection using sunglasses_keywords
        for label in labels:
            label_name = label['Name'].lower()
            
            # Use comprehensive keyword matching
            is_sunglasses = any(keyword in label_name for keyword in sunglasses_keywords)
            
            if is_sunglasses:
                frames_detected += 1
                color = colors.get(label_name, 'yellow')  # Default to yellow if not in colors dict
                
                if label['Instances']:
                    for instance in label['Instances']:
                        bbox = instance['BoundingBox']
                        
                        # Convert relative coordinates to absolute pixels
                        left = bbox['Left'] * img_width
                        top = bbox['Top'] * img_height
                        width = bbox['Width'] * img_width
                        height = bbox['Height'] * img_height
                        
                        # Calculate rectangle coordinates
                        x1 = left
                        y1 = top
                        x2 = left + width
                        y2 = top + height
                        
                        # Draw enhanced rectangle with thicker lines for better visibility
                        draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
                        
                        # Enhanced label text with sunglasses emoji
                        text = f"🕶️ {label['Name']} ({label['Confidence']:.1f}%)"
                        text_bbox = draw.textbbox((0, 0), text, font=font)
                        text_width = text_bbox[2] - text_bbox[0]
                        text_height = text_bbox[3] - text_bbox[1]
                        
                        # Position text above the bounding box
                        text_x = x1
                        text_y = max(0, y1 - text_height - 5)
                        
                        # Draw text background
                        draw.rectangle([text_x, text_y, text_x + text_width, text_y + text_height], 
                                     fill=color, outline=color)
                        
                        # Draw text
                        draw.text((text_x, text_y), text, fill='white', font=font)
        
        # Save the image with bounding boxes
        img.save(output_path)
        print(f"\n✓ Image with bounding boxes saved as: {output_path}")
        print(f"✓ Total eyeglass frames detected and marked: {frames_detected}")
        return output_path
        
    except Exception as e:
        print(f"Error drawing bounding boxes: {str(e)}")
        return None

# Main Execution
if __name__ == "__main__":
    print("Starting AWS Rekognition analysis...")
    print("Analyzing image for faces and eyeglasses...")
    
    # Detect faces and eyeglasses
    faces = detect_eyeglasses_in_faces(IMAGE_NAME)
    
    # Detect general labels in the image
    labels = detect_labels(IMAGE_NAME)
    
    # Summary
    eyeglasses_count = sum(1 for face in faces if face['Eyeglasses']['Value'])
    sunglasses_count = sum(1 for face in faces if face['Sunglasses']['Value'])
    
    # Enhanced glasses detection using sunglasses_keywords
    glasses_detected = any(
        any(keyword in label['Name'].lower() for keyword in sunglasses_keywords) 
        for label in labels
    )
    glasses_labels = [
        label for label in labels 
        if any(keyword in label['Name'].lower() for keyword in sunglasses_keywords)
    ]
    
    print(f"\n=== ENHANCED DETECTION SUMMARY ===")
    print(f"Total labels detected: {len(labels)}")
    print(f"Eyeglass/sunglasses related items: {len(glasses_labels)}")
    
    if glasses_detected:
        print(f"\n✅ EYEGLASS FRAMES DETECTED!")
        for glass_label in glasses_labels:
            confidence = glass_label['Confidence']
            confidence_emoji = "🔥" if confidence > 80 else "✅" if confidence > 60 else "⚠️"
            print(f"  {confidence_emoji} {glass_label['Name']}: {confidence:.2f}% confidence")
            if glass_label['Instances']:
                print(f"    📍 Found {len(glass_label['Instances'])} instance(s)")
                for i, instance in enumerate(glass_label['Instances']):
                    bbox = instance['BoundingBox']
                    print(f"      Instance {i+1}: Size {bbox['Width']:.2f}x{bbox['Height']:.2f}")
    
    if eyeglasses_count > 0 or sunglasses_count > 0:
        print("✓ Additional eyewear detected on faces!")
    elif glasses_detected:
        print("✓ Eyeglass frames detected as standalone objects!")
    else:
        print("❌ No eyewear detected - consider lowering confidence threshold.")
    
    # Draw bounding boxes on the image
    if glasses_detected and os.path.exists(IMAGE_NAME):
        print(f"\nDrawing bounding boxes on {IMAGE_NAME}...")
        output_file = draw_bounding_boxes(IMAGE_NAME, labels)
        if output_file:
            print(f"✓ Enhanced image created with all detected frames: {output_file}")
            print("\n🎨 Enhanced Detection Legend:")
            print("  🔴 Red: Glasses")
            print("  🔵 Blue: Sunglasses") 
            print("  🟢 Green: Accessories")
            print("  🟣 Purple: Black Sunglasses")
            print("  🟠 Orange: Eyewear")
            print("  🟡 Yellow: Fashion")
            print("  🟢 Lime: Eyeglasses")
            print("  🟤 Brown: Spectacles")
            print("\n💡 Tips for better detection:")
            print("  - Lower confidence threshold catches more frames")
            print("  - Increased max labels finds more objects")
            print("  - Enhanced keywords catch various frame types")
    else:
        if not os.path.exists(IMAGE_NAME):
            print(f"\n❌ Image file '{IMAGE_NAME}' not found. Cannot draw bounding boxes.")
        else:
            print(f"\n❌ No glasses detected. No bounding boxes to draw.")
