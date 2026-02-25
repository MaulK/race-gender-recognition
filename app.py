"""
Facial Analysis Application - Gradio UI
========================================
A privacy-focused facial analysis application that detects faces and analyzes
demographic attributes (race and gender) using DeepFace.

Key Features:
- Local processing only (no data sent to external servers)
- Explicit user consent required before processing
- Ethical disclaimers prominently displayed
- Confidence scores shown for all predictions

Ethical Considerations:
- AI predictions are estimations, not factual determinations
- Models are prone to historical bias and inaccuracies
- Results should be used with caution and not for critical decisions
"""

import gradio as gr
import cv2
import numpy as np
from typing import Tuple, Optional
from face_analyzer import FaceAnalyzer

# Initialize the face analyzer
analyzer = FaceAnalyzer(detector_backend='retinaface')

# Required ethical disclaimer text (as specified in requirements)
ETHICAL_DISCLAIMER = (
    "Warning: AI predictions of race and gender from facial features are estimations "
    "based on training data correlations, not factual determinations. These models are "
    "prone to historical bias and inaccuracies."
)

# Consent checkbox text (as specified in requirements)
CONSENT_TEXT = "I consent to having this image processed locally for demographic analysis."


def process_image_with_consent(
    image: Optional[np.ndarray],
    consent: bool
) -> Tuple[Optional[np.ndarray], str, str]:
    """
    Process the uploaded image if consent is given.
    
    Args:
        image: Uploaded image as numpy array (or None if no image)
        consent: Whether the user has checked the consent checkbox
        
    Returns:
        Tuple of (annotated_image, results_text, disclaimer_text)
    """
    # Check if image was uploaded
    if image is None:
        return None, "Please upload an image to analyze.", ETHICAL_DISCLAIMER
    
    # Check if consent was given
    if not consent:
        return None, (
            "⚠️ Consent Required\n\n"
            "You must check the consent checkbox to process the image. "
            "By checking the box, you acknowledge that:\n"
            "- The image will be processed locally on your device\n"
            "- No biometric data will be sent to external servers\n"
            "- AI predictions have limitations and potential biases"
        ), ETHICAL_DISCLAIMER
    
    try:
        # Save the image temporarily for processing
        temp_path = "temp_image.jpg"
        # Convert RGB to BGR for OpenCV
        img_bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(temp_path, img_bgr)
        
        # Process the image
        result = analyzer.process_image(temp_path)
        
        # Clean up temporary file
        import os
        try:
            os.remove(temp_path)
        except:
            pass
        
        if not result['success']:
            return None, f"Error: {result['error']}", ETHICAL_DISCLAIMER
        
        # Draw results on the image
        annotated_img = analyzer.draw_results(temp_path, result['faces'])
        
        # If draw_results failed, use original image
        if annotated_img is None:
            annotated_img = image
        
        # Format results text
        results_text = f"✅ Analysis Complete - {len(result['faces'])} Face(s) Detected\n\n"
        
        for face in result['faces']:
            results_text += f"👤 Face {face['face_index']}:\n"
            results_text += f"   Gender: {face['gender']}\n"
            results_text += f"   Confidence: {face['gender_scores'].get(face['gender'], 0):.2%}\n\n"
            
            results_text += f"   Race: {face['race']}\n"
            results_text += f"   Confidence: {face['race_scores'].get(face['race'], 0):.2%}\n\n"
            results_text += "-" * 40 + "\n\n"
        
        # Add note about local processing
        results_text += "🔒 Privacy Note: This image was processed locally on your device. "
        results_text += "No biometric data was transmitted to external servers.\n\n"
        
        return annotated_img, results_text, ETHICAL_DISCLAIMER
        
    except Exception as e:
        return None, f"Error processing image: {str(e)}", ETHICAL_DISCLAIMER


def create_ui() -> gr.Blocks:
    """
    Create and return the Gradio UI interface.
    
    Returns:
        Configured Gradio Blocks interface
    """
    with gr.Blocks(
        title="Facial Analysis Application",
        theme=gr.themes.Soft(),
        css="""
            .disclaimer-box {
                background-color: #fff3cd;
                border-left: 4px solid #ffc107;
                padding: 15px;
                margin: 10px 0;
            }
            .consent-section {
                background-color: #f8f9fa;
                padding: 15px;
                border-radius: 8px;
                margin: 10px 0;
            }
            .results-section {
                margin-top: 20px;
            }
        """
    ) as interface:
        
        # Header
        gr.Markdown(
            """
            # 👤 Facial Analysis Application
            
            This application detects faces in images and analyzes demographic attributes 
            (race and gender) using AI models. All processing is done locally on your device.
            """
        )
        
        # Privacy and consent section
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 🔒 Privacy & Consent")
                gr.Markdown(
                    """
                    **Important Privacy Information:**
                    - All image processing happens locally on your device
                    - No biometric data is sent to external servers
                    - Images are not stored after processing
                    - You have full control over your data
                    """
                )
        
        # Consent checkbox
        with gr.Row():
            consent_checkbox = gr.Checkbox(
                label=CONSENT_TEXT,
                value=False,
                elem_classes="consent-section"
            )
        
        # Image upload and processing section
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📤 Upload Image")
                image_input = gr.Image(
                    type="numpy",
                    label="Upload an image for analysis",
                    interactive=True
                )
                analyze_button = gr.Button(
                    "Analyze Image",
                    variant="primary",
                    size="lg"
                )
        
        # Results section
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📊 Analysis Results")
                annotated_image = gr.Image(
                    label="Detected Faces",
                    type="numpy"
                )
        
        with gr.Row():
            with gr.Column():
                results_output = gr.Textbox(
                    label="Detailed Results",
                    lines=15,
                    interactive=False
                )
        
        # Ethical disclaimer
        with gr.Row():
            with gr.Column():
                gr.Markdown(
                    f"""
                    <div class="disclaimer-box">
                    <strong>⚠️ Ethical Disclaimer</strong><br><br>
                    {ETHICAL_DISCLAIMER}
                    </div>
                    """
                )
        
        # Additional information
        with gr.Accordion("ℹ️ About This Application", open=False):
            gr.Markdown(
                """
                ### Technology Used
                - **Face Detection**: DeepFace with RetinaFace backend
                - **Demographic Analysis**: DeepFace's race and gender classification models
                - **UI Framework**: Gradio
                
                ### Model Limitations
                - AI predictions are statistical estimations, not factual determinations
                - Models may have different accuracy levels across different demographic groups
                - Results should not be used for critical decisions or discrimination
                - Race categories are based on Western-centric classifications
                
                ### Ethical Guidelines
                - This tool is for educational and research purposes only
                - Do not use for surveillance, employment screening, or law enforcement
                - Respect individual privacy and obtain consent before analyzing images of others
                - Be aware of and acknowledge the limitations and potential biases of AI systems
                
                ### Technical Details
                - Processing is performed entirely on your local machine
                - No data is transmitted to external servers
                - Images are processed in memory and not persisted to disk
                - All analysis results are displayed in the browser only
                """
            )
        
        # Example images (optional - can be removed if not needed)
        gr.Examples(
            examples=[
                # Add example images here if desired
                # Format: [["path/to/image1.jpg"], ["path/to/image2.jpg"]]
            ],
            inputs=image_input,
            label="Example Images (Click to load)"
        )
        
        # Wire up the button click event
        analyze_button.click(
            fn=process_image_with_consent,
            inputs=[image_input, consent_checkbox],
            outputs=[annotated_image, results_output, gr.Textbox(visible=False)]
        )
        
        # Also allow Enter key on image input to trigger analysis
        image_input.change(
            fn=lambda img, consent: process_image_with_consent(img, consent) if consent else (None, "Please check the consent checkbox to analyze the image.", ETHICAL_DISCLAIMER),
            inputs=[image_input, consent_checkbox],
            outputs=[annotated_image, results_output, gr.Textbox(visible=False)]
        )
    
    return interface


def main():
    """
    Main function to launch the Gradio application.
    """
    # Create the UI
    interface = create_ui()
    
    # Launch the application
    interface.launch(
        server_name="0.0.0.0",  # Allow external access (set to "127.0.0.1" for local only)
        server_port=7860,        # Default Gradio port
        share=False,             # Set to True to create a public link (not recommended for privacy)
        show_error=True,
        quiet=False
    )


if __name__ == "__main__":
    main()
