# Facial Analysis Application - Project Plan

## Overview
A Python-based facial analysis application using DeepFace for face detection and demographic attribute analysis (race and gender), with Gradio UI, privacy safeguards, and ethical guardrails.

## Technology Stack

| Component | Technology | Rationale |
|-----------|-----------|-----------|
| Face Detection & Analysis | DeepFace | Comprehensive library with multiple backends, built-in race/gender analysis |
| UI Framework | Gradio | Simple setup, excellent for ML demos, built-in components |
| Image Processing | OpenCV, Pillow | Standard Python image handling libraries |
| Backend | Python 3.9+ | Compatibility with DeepFace and Gradio |

## Project Structure

```
race-gender-recognition/
├── app.py                    # Main Gradio application
├── face_analyzer.py          # DeepFace analysis module
├── requirements.txt          # Python dependencies
├── README.md                 # Setup and usage instructions
├── BIAS_DOCUMENTATION.md     # DeepFace bias handling explanation
└── plans/
    └── project-plan.md       # This file
```

## Architecture Diagram

```mermaid
flowchart TD
    A[User Uploads Image] --> B{Consent Checkbox Checked?}
    B -->|No| C[Display Error: Consent Required]
    B -->|Yes| D[Load Image]
    D --> E[Face Detection Module]
    E --> F[DeepFace Analysis]
    F --> G[Extract Race & Gender]
    G --> H[Generate Results]
    H --> I[Display Results with Disclaimer]
    I --> J[Show Ethical Warning]
```

## Implementation Details

### 1. requirements.txt
Dependencies needed:
- `deepface` - Face detection and analysis
- `gradio` - UI framework
- `opencv-python-headless` - Image processing
- `Pillow` - Image handling
- `tf-keras` - Required by DeepFace
- `tensorflow` - Backend for DeepFace models

### 2. face_analyzer.py - Core Analysis Module

**Functions:**
- `detect_faces(image_path)` - Detect faces using MTCNN/RetinaFace
- `analyze_demographics(image_path)` - Extract race and gender attributes
- `process_image(image)` - Complete pipeline from image to results

**Key Features:**
- Local processing only (no external API calls)
- Error handling for no faces detected
- Returns confidence scores for each prediction
- Supports multiple face detection backends

### 3. app.py - Gradio UI Application

**Components:**
1. **Image Upload Component** - `gr.Image(type="filepath")`
2. **Consent Checkbox** - `gr.Checkbox(label="I consent to having this image processed locally for demographic analysis.")`
3. **Submit Button** - Triggers analysis
4. **Results Display** - Shows detected faces with bounding boxes and predictions
5. **Disclaimer Box** - Prominent warning about AI limitations

**Logic Flow:**
1. User uploads image
2. Consent checkbox must be checked
3. If unchecked, show error message
4. If checked, process image locally
5. Display results with ethical disclaimer

### 4. Ethical Safeguards

**Consent Mechanism:**
- Checkbox must be explicitly checked
- Clear, unambiguous consent text
- Processing blocked without consent

**Disclaimer Display:**
- Required text: *"Warning: AI predictions of race and gender from facial features are estimations based on training data correlations, not factual determinations. These models are prone to historical bias and inaccuracies."*
- Displayed prominently alongside results
- Cannot be dismissed or hidden

**Privacy Guarantees:**
- All processing done locally
- No data transmitted to external servers
- No storage of uploaded images
- No biometric data retention

## DeepFace Bias Handling Documentation

### Understanding Algorithmic Bias in Face Analysis

**Training Data Limitations:**
- DeepFace's demographic models are trained on datasets like FairFace, UTKFace, and others
- These datasets have known demographic skews (e.g., overrepresentation of certain ethnicities, age groups)
- Performance varies significantly across different demographic groups

**Common Bias Patterns:**
- Higher accuracy for lighter-skinned individuals vs. darker-skinned individuals
- Better performance on male faces vs. female faces in some models
- Age-related performance variations
- Cross-race recognition challenges

**Mitigation Approaches:**
1. **Confidence Thresholding** - Only display results above certain confidence levels
2. **Multiple Model Comparison** - Use ensemble approaches when possible
3. **Transparent Reporting** - Show confidence scores to users
4. **Explicit Disclaimers** - Clear communication about limitations

**FairFace Model Specifics:**
- Trained on ~87,000 images with balanced race/gender distribution
- 7 race categories: White, Black, East Asian, Southeast Asian, Indian, Middle Eastern, Latino
- 2 gender categories: Male, Female
- Note: These categories are Western-centric and may not align with all cultural understandings of race/ethnicity

## Security & Privacy Considerations

1. **Local Processing Only**
   - No network calls to third-party APIs
   - All computation happens on user's machine

2. **No Data Persistence**
   - Uploaded images are not saved
   - No biometric templates are stored
   - No logging of user data

3. **User Control**
   - Explicit consent required
   - User can cancel at any time
   - Results are displayed, not stored

## Testing Checklist

- [ ] Face detection works on various image formats (JPG, PNG, etc.)
- [ ] Multiple faces in single image are detected
- [ ] Consent checkbox properly blocks processing when unchecked
- [ ] Disclaimer is always displayed with results
- [ ] No network calls made during processing
- [ ] Error handling for corrupted or non-image files
- [ ] Confidence scores are displayed
- [ ] UI is responsive and user-friendly

## Future Enhancements (Optional)

1. Add age estimation alongside race/gender
2. Support for video input
3. Export results as JSON
4. Batch processing for multiple images
5. Model selection UI (choose between different backends)
6. Confidence threshold adjustment slider
