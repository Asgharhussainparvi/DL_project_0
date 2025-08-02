import streamlit as st
import onnxruntime as ort
import cv2
import numpy as np
from PIL import Image

# Load the ONNX model
@st.cache_resource
def load_model():
    return ort.InferenceSession("best.onnx")

session = load_model()
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# Define the class names
CLASS_NAMES = ['raw banana', 'raw mango', 'ripe banana', 'ripe mango', 'ripe apple', 'raw apple']
INPUT_SHAPE = (640, 640)

st.title("Image Classification with ONNX Model")
st.write("Upload an image or use your webcam to classify raw/ripe fruits.")

# Thresholds as configurable sliders
st.sidebar.header("Detection Thresholds")
CONF_THRESHOLD = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.25, 0.05)
NMS_THRESHOLD = st.sidebar.slider("NMS Threshold", 0.0, 1.0, 0.45, 0.05)

def preprocess_image(image):
    # Convert PIL Image to OpenCV format (numpy array)
    image_np = np.array(image)
    if image_np.shape[2] == 4:  # Remove alpha channel if present
        image_np = image_np[:, :, :3]
    
    # Convert BGR to RGB if necessary (OpenCV reads as BGR, PIL as RGB)
    # Assuming model expects RGB, so convert if OpenCV reads it as BGR (which it does from np.array).
    # PIL Image.open usually reads in RGB. If it's already RGB, this converts to BGR then back to RGB in the next step.
    # Let's ensure it's RGB for the model input, so convert to RGB here if it's BGR.
    if len(image_np.shape) == 3 and image_np.shape[2] == 3: # Check if it's a 3-channel image
        image_rgb = cv2.cvtColor(image_np, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = image_np # Use as is if not 3-channel or already RGB

    # Resize to 640x640
    image_resized = cv2.resize(image_rgb, INPUT_SHAPE)
    
    # Normalize pixel values to 0-1 and transpose to (Channels, Height, Width)
    image_normalized = image_resized.astype(np.float32) / 255.0
    image_transposed = np.transpose(image_normalized, (2, 0, 1))
    
    # Add batch dimension
    image_final = np.expand_dims(image_transposed, axis=0);
    
    return image_final, image_np # Return preprocessed image for model and original numpy array for drawing

def postprocess_output(output, original_image_shape, conf_threshold, nms_threshold):
    # output shape is [1, 10, 8400]
    predictions = np.squeeze(output[0]).T  # Transpose to [8400, 10]
    
    # Extract boxes, confidence scores, and class scores
    # Assuming 10 features: [x, y, w, h, class0_score, ..., class5_score]
    # Bounding boxes (cx, cy, w, h)
    boxes = predictions[:, :4]
    # Class scores (assuming last 6 values are class probabilities)
    class_scores = predictions[:, 4:]
    
    # Get best class and its score for each prediction
    class_ids = np.argmax(class_scores, axis=1)
    confidences = np.max(class_scores, axis=1)
    
    # Filter out low confidence detections
    valid_indices = confidences > conf_threshold
    boxes = boxes[valid_indices]
    confidences = confidences[valid_indices]
    class_ids = class_ids[valid_indices]

    # Convert boxes from cx, cy, w, h to x1, y1, x2, y2
    # The model outputs normalized coordinates, so scale them back
    img_h, img_w, _ = original_image_shape
    
    boxes_xyxy = np.copy(boxes)
    boxes_xyxy[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2) * img_w # x1
    boxes_xyxy[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2) * img_h # y1
    boxes_xyxy[:, 2] = (boxes[:, 0] + boxes[:, 2] / 2) * img_w # x2
    boxes_xyxy[:, 3] = (boxes[:, 1] + boxes[:, 3] / 2) * img_h # y2
    
    # Apply Non-Maximum Suppression (NMS)
    # OpenCV NMSBoxes expects boxes in [x1, y1, w, h] format
    boxes_for_nms = np.copy(boxes)
    boxes_for_nms[:, 0] = (boxes[:, 0] - boxes[:, 2] / 2) * img_w # x
    boxes_for_nms[:, 1] = (boxes[:, 1] - boxes[:, 3] / 2) * img_h # y
    boxes_for_nms[:, 2] = boxes[:, 2] * img_w # width
    boxes_for_nms[:, 3] = boxes[:, 3] * img_h # height

    indices = cv2.dnn.NMSBoxes(boxes_for_nms.tolist(), confidences.tolist(), conf_threshold, nms_threshold)
    
    final_boxes = []
    final_confidences = []
    final_class_ids = []

    if len(indices) > 0:
        for i in indices.flatten():
            final_boxes.append(boxes_xyxy[i].astype(int))
            final_confidences.append(confidences[i])
            final_class_ids.append(class_ids[i])
            
    return final_boxes, final_confidences, final_class_ids

def draw_boxes_on_image(image_np, boxes, confidences, class_ids):
    image_with_boxes = image_np.copy()
    for i in range(len(boxes)):
        x1, y1, x2, y2 = boxes[i]
        label = CLASS_NAMES[class_ids[i]]
        confidence = confidences[i]
        
        color = (0, 255, 0) # Green color for bounding box
        cv2.rectangle(image_with_boxes, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image_with_boxes, f"{label}: {confidence:.2f}", (x1, y1 - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
    return image_with_boxes

def predict_and_draw(image, conf_threshold, nms_threshold):
    # Preprocess the image, get original image for drawing
    processed_image, original_image_np = preprocess_image(image)
    
    outputs = session.run([output_name], {input_name: processed_image})
    
    # Post-process the output to get bounding boxes and class IDs
    boxes, confidences, class_ids = postprocess_output(outputs, original_image_np.shape, conf_threshold, nms_threshold)
    
    # Draw bounding boxes and labels on the original image
    image_with_boxes = draw_boxes_on_image(original_image_np, boxes, confidences, class_ids)
    
    # If no detections, just return the original image
    if not boxes:
        st.write("No objects detected with the current confidence threshold.")
    
    return Image.fromarray(image_with_boxes) # Convert back to PIL Image for Streamlit

option = st.radio("Choose input method:", ("Upload Image", "Webcam"))

if option == "Upload Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        # Display the original image first
        st.image(image, caption='Original Image.', use_column_width=True)
        st.write("")
        st.write("Processing...")

        if st.button("Predict"):
            result_image = predict_and_draw(image, CONF_THRESHOLD, NMS_THRESHOLD)
            st.image(result_image, caption='Prediction with Bounding Boxes.', use_column_width=True)

elif option == "Webcam":
    st.warning("Webcam input is experimental and might not work in all environments (e.g., local browser, not deployed app).")
    run_webcam = st.checkbox("Enable Webcam")

    if run_webcam:
        st.write("Click 'Capture Image' to take a photo.")
        img_file_buffer = st.camera_input("Take a picture")

        if img_file_buffer is not None:
            image = Image.open(img_file_buffer)
            # Display the processed image directly on the same spot
            result_image = predict_and_draw(image, CONF_THRESHOLD, NMS_THRESHOLD)
            st.image(result_image, caption='Live Prediction.', use_column_width=True) 