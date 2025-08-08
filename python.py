import boto3
import time
from PIL import Image, ImageDraw, ImageFont, ImageOps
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
IMAGE_NAME = 'IMG_8173 (2).jpg'

# Enhanced sunglasses detection keywords with focus on rectangular and tilted frames
sunglasses_keywords = [
    'glasses', 'sunglasses', 'accessories', 'blacksunglasses', 
    'eyewear', 'aviator', 'rayban', 'fashion', 'shades',
    'eyeglasses', 'spectacles', 'goggles', 'rectangular frames',
    'rectangularframes', 'rectangular', 'square frames', 'squareframes',
    'square', 'geometric', 'angular', 'round', 'round frames',
    'roundframes', 'circular', 'cat eye', 'cateye', 'cat-eye',
    'vintage', 'retro', 'oval', 'ovalframes', 'oval frames',
    'tilted', 'angled', 'rotated', 'slanted', 'diagonal',
    # Enhanced keywords for offset and tilted rectangular frames
    'offset', 'shifted', 'askew', 'crooked', 'sideways',
    'oblique', 'skewed', 'positioned', 'misaligned', 'displaced',
    'leftward', 'rightward', 'angled left', 'angled right',
    'tilt left', 'tilt right', 'lean left', 'lean right',
    'rectangle', 'rectangular eyewear', 'box frames', 'boxframes',
    'squared', 'angular frames', 'angularframes', 'straight',
    'linear', 'horizontal', 'vertical', 'parallel', 'perpendicular'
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

# Function to analyze bounding box shape and detect rectangular frames
def analyze_frame_shape(bbox, label_name):
    """
    Analyze bounding box dimensions to identify rectangular frames.
    Returns enhanced label information for better rectangular frame detection.
    """
    width_ratio = bbox['Width']
    height_ratio = bbox['Height']
    aspect_ratio = width_ratio / height_ratio if height_ratio > 0 else 1
    
    # Detect potential rectangular frames based on aspect ratio and size
    is_rectangular = False
    shape_info = ""
    
    # Typical rectangular glasses have width > height (landscape orientation)
    if 1.5 <= aspect_ratio <= 4.0:  # Wide rectangular frames
        is_rectangular = True
        shape_info = "wide_rectangular"
    elif 0.7 <= aspect_ratio <= 1.3:  # Square-ish rectangular frames
        is_rectangular = True
        shape_info = "square_rectangular"
    elif 0.25 <= aspect_ratio < 0.7:  # Tall rectangular frames (portrait)
        is_rectangular = True
        shape_info = "tall_rectangular"
    
    # Check for tilted frames by analyzing position and size patterns
    center_x = bbox['Left'] + (bbox['Width'] / 2)
    center_y = bbox['Top'] + (bbox['Height'] / 2)
    
    # Detect potential offset or tilted positioning
    is_offset = False
    position_info = ""
    
    if center_x < 0.3:  # Left side of image
        is_offset = True
        position_info = "left_positioned"
    elif center_x > 0.7:  # Right side of image
        is_offset = True
        position_info = "right_positioned"
    elif 0.3 <= center_x <= 0.7:  # Center positioned
        position_info = "center_positioned"
    
    return {
        'is_rectangular': is_rectangular,
        'shape_info': shape_info,
        'is_offset': is_offset,
        'position_info': position_info,
        'aspect_ratio': aspect_ratio,
        'center_x': center_x,
        'center_y': center_y
    }

# Function to detect labels (objects) in the image
def detect_labels(image_path):
    try:
        with open(image_path, 'rb') as image_file:
            image_bytes = image_file.read()
        
        response = rekognition.detect_labels(
            Image={'Bytes': image_bytes},
            MaxLabels=75,  # Increased further to catch more objects including tilted frames
            MinConfidence=30  # Lowered to 30 to catch subtle/offset rectangular frames
        )
        
        print(f"\nLabel detection results for {IMAGE_NAME}:")
        
        # Enhanced filtering using sunglasses_keywords with shape analysis
        sunglasses_found = []
        rectangular_frames_found = []
        
        for label in response['Labels']:
            label_name = label['Name'].lower()
            
            # Check if label contains any sunglasses-related keywords
            is_sunglasses_related = any(keyword in label_name for keyword in sunglasses_keywords)
            
            if is_sunglasses_related:
                sunglasses_found.append(label)
                print(f"🕶️  SUNGLASSES DETECTED: {label['Name']} (confidence: {label['Confidence']:.2f}%)")
                
                # Analyze each instance for rectangular frame characteristics
                if label['Instances']:
                    for instance in label['Instances']:
                        bbox = instance['BoundingBox']
                        shape_analysis = analyze_frame_shape(bbox, label_name)
                        
                        if shape_analysis['is_rectangular']:
                            rectangular_frames_found.append({
                                'label': label,
                                'instance': instance,
                                'analysis': shape_analysis
                            })
                            print(f"    📐 RECTANGULAR FRAME: {shape_analysis['shape_info']} (aspect ratio: {shape_analysis['aspect_ratio']:.2f})")
                            print(f"    📍 POSITION: {shape_analysis['position_info']} (center_x: {shape_analysis['center_x']:.2f})")
                        
                        print(f"    📦 Instance - Left: {bbox['Left']:.3f}, Top: {bbox['Top']:.3f}, Width: {bbox['Width']:.3f}, Height: {bbox['Height']:.3f}")
            else:
                print(f"Label: {label['Name']} (confidence: {label['Confidence']:.2f}%)")
                
            if label['Instances']:
                for instance in label['Instances']:
                    bbox = instance['BoundingBox']
        print(f"\n📊 Total sunglasses-related items found: {len(sunglasses_found)}")
        print(f"📐 Rectangular frames specifically detected: {len(rectangular_frames_found)}")
        
        # Print detailed analysis of rectangular frames
        if rectangular_frames_found:
            print(f"\n🔍 DETAILED RECTANGULAR FRAME ANALYSIS:")
            for i, frame_data in enumerate(rectangular_frames_found):
                analysis = frame_data['analysis']
                label = frame_data['label']
                print(f"  Frame {i+1}: {label['Name']}")
                print(f"    Shape: {analysis['shape_info']}")
                print(f"    Position: {analysis['position_info']}")
                print(f"    Aspect Ratio: {analysis['aspect_ratio']:.2f}")
                print(f"    Confidence: {label['Confidence']:.2f}%")
        
        return response['Labels']
    
    except Exception as e:
        print(f"Error during label detection: {str(e)}")
        return []

# Function to draw bounding boxes on image
def draw_bounding_boxes(image_path, labels, output_path=None):
    try:
        # Create unique output filename based on input image name
        if output_path is None:
            base_name = os.path.splitext(os.path.basename(image_path))[0]
            output_path = f"{base_name}_with_boxes.jpg"
        
        # Open the original image
        img = Image.open(image_path)
        
        # Automatically handle EXIF orientation to prevent rotation issues
        img = ImageOps.exif_transpose(img)
        
        draw = ImageDraw.Draw(img)
        
        # Get image dimensions
        img_width, img_height = img.size
        
        # Try to use a font, fallback to default if not available
        try:
            font = ImageFont.truetype("arial.ttf", 20)
        except:
            font = ImageFont.load_default()
        
        # Enhanced colors for different types of sunglasses including tilted rectangles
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
            'goggles': 'gray',
            'rectangular frames': 'darkblue',
            'rectangularframes': 'darkblue',
            'rectangular': 'navy',
            'square frames': 'darkgreen',
            'squareframes': 'darkgreen',
            'square': 'forestgreen',
            'geometric': 'darkred',
            'angular': 'maroon',
            'round': 'gold',
            'round frames': 'goldenrod',
            'roundframes': 'goldenrod',
            'circular': 'darkorange',
            'cat eye': 'hotpink',
            'cateye': 'hotpink',
            'cat-eye': 'deeppink',
            'vintage': 'darkviolet',
            'retro': 'indigo',
            'oval': 'olive',
            'ovalframes': 'olive',
            'oval frames': 'darkolivegreen',
            'tilted': 'coral',
            'angled': 'salmon',
            'rotated': 'tomato',
            'slanted': 'orangered',
            'diagonal': 'crimson',
            # New colors for offset and tilted rectangular frames
            'offset': 'mediumblue',
            'shifted': 'steelblue',
            'askew': 'dodgerblue',
            'crooked': 'royalblue',
            'sideways': 'cornflowerblue',
            'oblique': 'lightslategray',
            'skewed': 'slategray',
            'positioned': 'darkslategray',
            'misaligned': 'dimgray',
            'displaced': 'lightsteelblue',
            'leftward': 'mediumturquoise',
            'rightward': 'darkturquoise',
            'angled left': 'cadetblue',
            'angled right': 'teal',
            'tilt left': 'darkcyan',
            'tilt right': 'lightseagreen',
            'lean left': 'mediumseagreen',
            'lean right': 'seagreen',
            'rectangle': 'midnightblue',
            'rectangular eyewear': 'darkslateblue',
            'box frames': 'mediumslateblue',
            'boxframes': 'slateblue',
            'squared': 'blueviolet',
            'angular frames': 'darkmagenta',
            'angularframes': 'mediumorchid',
            'straight': 'darkorchid',
            'linear': 'mediumvioletred',
            'horizontal': 'palevioletred',
            'vertical': 'deepskyblue',
            'parallel': 'lightskyblue',
            'perpendicular': 'skyblue'
        }
        
        frames_detected = 0
        
        # Enhanced detection using sunglasses_keywords with shape analysis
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
                        
                        # Draw simple rectangle with original color scheme
                        draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
        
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
            print("  🔷 Dark Blue: Rectangular Frames")
            print("  🔹 Navy: Rectangular")
            print("  🟢 Dark Green: Square Frames")
            print("  🌲 Forest Green: Square")
            print("  🔴 Dark Red: Geometric")
            print("  🟫 Maroon: Angular")
            print("  🟨 Gold: Round")
            print("  🟨 Goldenrod: Round Frames")
            print("  🟠 Dark Orange: Circular")
            print("  💗 Hot Pink: Cat Eye")
            print("  💖 Deep Pink: Cat-Eye")
            print("  🟣 Dark Violet: Vintage")
            print("  🟦 Indigo: Retro")
            print("  🫒 Olive: Oval")
            print("  🫒 Dark Olive: Oval Frames")
            print("  🪸 Coral: Tilted")
            print("  🍣 Salmon: Angled")
            print("  🍅 Tomato: Rotated")
            print("  🟠 Orange Red: Slanted")
            print("  🔴 Crimson: Diagonal")
            print("\n💡 Tips for better detection:")
            print("  - Lower confidence threshold catches more frames")
            print("  - Increased max labels finds more objects")
            print("  - Enhanced keywords catch various frame types")
            print("  - Simple, accurate bounding boxes")
    else:
        if not os.path.exists(IMAGE_NAME):
            print(f"\n❌ Image file '{IMAGE_NAME}' not found. Cannot draw bounding boxes.")
        else:
            print(f"\n❌ No glasses detected. No bounding boxes to draw.")
