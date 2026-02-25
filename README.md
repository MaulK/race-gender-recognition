# Facial Analysis Application

A privacy-focused facial analysis application that detects faces and analyzes demographic attributes (race and gender) using DeepFace. All processing is done locally on your device - no biometric data is sent to external servers.

## ⚠️ Important Disclaimer

**Warning: AI predictions of race and gender from facial features are estimations based on training data correlations, not factual determinations. These models are prone to historical bias and inaccuracies.**

Please read the [BIAS_DOCUMENTATION.md](BIAS_DOCUMENTATION.md) for detailed information about algorithmic bias and ethical considerations.

## Features

- 🔒 **Privacy-First**: All processing happens locally - no data leaves your device
- 👤 **Face Detection**: Robust face detection using RetinaFace
- 📊 **Demographic Analysis**: Race and gender classification with confidence scores
- ✅ **Explicit Consent**: User must consent before any processing occurs
- ⚠️ **Ethical Disclaimers**: Clear warnings about AI limitations displayed with results
- 🎨 **User-Friendly Interface**: Simple Gradio-based web UI

## Technology Stack

| Component | Technology |
|-----------|-----------|
| Face Detection & Analysis | DeepFace |
| UI Framework | Gradio |
| Image Processing | OpenCV, Pillow |
| Backend | Python 3.9+ |

## Requirements

- Python 3.9 or higher
- 4GB+ RAM (8GB recommended)
- ~500MB disk space for model downloads

## Installation

### 1. Clone or Download the Project

```bash
cd race-gender-recognition
```

### 2. Create a Virtual Environment (Recommended)

```bash
# On macOS/Linux
python3 -m venv venv
source venv/bin/activate

# On Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

This will install:
- `deepface` - Face detection and analysis library
- `gradio` - UI framework
- `opencv-python-headless` - Image processing
- `Pillow` - Image handling
- `tensorflow` - Deep learning backend

**Note**: The first time you run the application, DeepFace will automatically download the required models (RetinaFace, FairFace, etc.). This may take several minutes and requires an internet connection. After the initial download, the application works entirely offline.

## Usage

### Running the Application

```bash
python app.py
```

The application will start and display a URL (typically `http://127.0.0.1:7860`). Open this URL in your web browser.

### Using the Web Interface

1. **Upload an Image**: Click the upload area and select an image file (JPG, PNG, etc.)

2. **Provide Consent**: Check the consent checkbox:
   > "I consent to having this image processed locally for demographic analysis."

3. **Click Analyze**: Press the "Analyze Image" button to process your image

4. **View Results**: The application will display:
   - Annotated image with detected faces and bounding boxes
   - Detailed results including race, gender, and confidence scores for each face
   - Ethical disclaimer

### Using the Module Directly

You can also use the `face_analyzer` module directly in your Python code:

```python
from face_analyzer import FaceAnalyzer

# Initialize the analyzer
analyzer = FaceAnalyzer(detector_backend='retinaface')

# Process an image
result = analyzer.process_image('path/to/image.jpg')

if result['success']:
    for face in result['faces']:
        print(f"Face {face['face_index']}:")
        print(f"  Gender: {face['gender']}")
        print(f"  Race: {face['race']}")
else:
    print(f"Error: {result['error']}")
```

## Project Structure

```
race-gender-recognition/
├── app.py                    # Main Gradio application
├── face_analyzer.py          # Core analysis module
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── BIAS_DOCUMENTATION.md     # Detailed bias documentation
└── plans/
    └── project-plan.md       # Detailed project plan
```

## Configuration

### Changing the Face Detection Backend

You can change the face detection backend in [`face_analyzer.py`](face_analyzer.py) by modifying the `detector_backend` parameter:

```python
analyzer = FaceAnalyzer(detector_backend='retinaface')  # Default
# Options: 'retinaface', 'mtcnn', 'opencv', 'ssd'
```

| Backend | Accuracy | Speed | Notes |
|---------|----------|-------|-------|
| RetinaFace | High | Medium | Best overall accuracy |
| MTCNN | High | Slow | Good accuracy, slower processing |
| OpenCV | Medium | Fast | Fastest, lower accuracy |
| SSD | Medium-High | Fast | Good balance of speed/accuracy |

### Adjusting Detection Sensitivity

To detect faces even when the model is uncertain, set `enforce_detection=False`:

```python
analyzer = FaceAnalyzer(detector_backend='retinaface', enforce_detection=False)
```

## Privacy and Data Handling

### What Happens to Your Data?

1. **Processing**: Images are processed locally in memory
2. **Temporary Storage**: A temporary file may be created during processing and immediately deleted
3. **No Persistence**: No images or biometric data are stored permanently
4. **No Transmission**: No data is sent to external servers
5. **User Control**: You can close the browser tab at any time to stop processing

### Network Requirements

- **Initial Setup**: Internet connection required to download models (one-time)
- **Operation**: No internet connection required after models are downloaded
- **No API Calls**: The application does not communicate with any external APIs

## Ethical Considerations

### Appropriate Uses

✅ Educational purposes and learning about AI
✅ Research on algorithmic bias (with proper ethics approval)
✅ Personal use on your own photos
✅ Understanding how AI perceives faces

### Inappropriate Uses

❌ Surveillance or monitoring individuals without consent
❌ Employment screening or hiring decisions
❌ Law enforcement or predictive policing
❌ Discrimination based on demographic predictions
❌ Critical decision-making (medical, financial, legal)

### Best Practices

1. **Always obtain consent** before analyzing images of others
2. **Communicate limitations** - predictions are estimates, not facts
3. **Protect privacy** - don't store biometric data unnecessarily
4. **Consider context** - think about potential harms of using results
5. **Advocate for better data** - support efforts to create more diverse datasets

For detailed information about algorithmic bias, see [`BIAS_DOCUMENTATION.md`](BIAS_DOCUMENTATION.md).

## Troubleshooting

### "No module named 'deepface'" Error

Make sure you installed all dependencies:
```bash
pip install -r requirements.txt
```

### TensorFlow Installation Issues

If you encounter TensorFlow installation issues, try:
```bash
pip install --upgrade pip
pip install tensorflow
```

### Low Memory / Slow Performance

- Close other applications to free up RAM
- Use a faster detection backend (e.g., 'opencv' instead of 'retinaface')
- Process smaller images

### No Faces Detected

- Ensure faces are clearly visible in the image
- Try different lighting conditions
- Check that the image is not too blurry
- Try a different detection backend

### Port Already in Use

If port 7860 is already in use, modify [`app.py`](app.py):
```python
interface.launch(server_port=7861)  # Use a different port
```

## Development

### Running Tests

```bash
# Test the face analyzer module directly
python face_analyzer.py path/to/test/image.jpg
```

### Adding Features

The modular structure allows easy extension:

- Add new analysis attributes in [`face_analyzer.py`](face_analyzer.py)
- Modify the UI in [`app.py`](app.py)
- Update dependencies in [`requirements.txt`](requirements.txt)

## License

This project is provided for educational and research purposes. Please ensure you comply with all applicable laws and regulations when using this software.

## Credits

- [DeepFace](https://github.com/serengil/deepface) - Face recognition and demographic analysis
- [Gradio](https://gradio.app/) - UI framework
- [FairFace](https://github.com/joojs/fairface) - Race and gender classification model
- [RetinaFace](https://github.com/deepinsight/insightface) - Face detection model

## Support

For issues or questions:
1. Check the [BIAS_DOCUMENTATION.md](BIAS_DOCUMENTATION.md) for bias-related questions
2. Review the [project plan](plans/project-plan.md) for technical details
3. Consult the [DeepFace documentation](https://deepface.readthedocs.io/) for library-specific issues

## Acknowledgments

This application was developed with attention to ethical AI principles and privacy considerations. The goal is to provide a tool for understanding AI capabilities and limitations while promoting responsible use of facial recognition technology.
