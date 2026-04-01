# 🩺 Advanced Diabetes Risk Predictor with XAI

A comprehensive web application for diabetes risk prediction using machine learning and explainable AI (XAI) techniques. This project provides both a standalone HTML interface and a Flask backend for advanced predictions with SHAP explanations.

## 🌟 Features

- **Real-time Diabetes Risk Prediction**: Get instant predictions based on health metrics
- **Explainable AI (XAI)**: Understand why the model makes specific predictions using SHAP
- **Interactive Visualizations**: Feature importance charts and SHAP waterfall plots
- **Multiple Interfaces**: Standalone HTML and Flask web application
- **Comprehensive Analysis**: Detailed risk assessment with confidence scores
- **Responsive Design**: Modern, mobile-friendly interface

## 📊 Dataset

The model is trained on the **Pima Indian Diabetes Dataset** which includes:
- Pregnancies
- Glucose level
- Blood pressure
- Skin thickness
- Insulin level
- BMI (Body Mass Index)
- Diabetes pedigree function
- Age

## 🚀 Quick Start

### Option 1: Standalone HTML (No Installation Required)

1. **Download the files**:
   ```bash
   # Download the HTML file
   wget https://raw.githubusercontent.com/your-repo/diabetes_xai_predictor.html
   ```

2. **Open in browser**:
   - Simply open `diabetes_xai_predictor.html` in any modern web browser
   - No server setup required!

### Option 2: Flask Web Application (Full Features)

1. **Clone the repository**:
   ```bash
   git clone <your-repo-url>
   cd diabetes-xai-predictor
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare the dataset**:
   - Download the diabetes dataset and save it as `diabetes.csv` in the project root
   - Or use the provided sample data

5. **Train the model** (optional - model will be trained automatically if not found):
   ```bash
   python train_model.py
   ```

6. **Run the Flask application**:
   ```bash
   python app.py
   ```

7. **Access the application**:
   - Open your browser and go to `http://localhost:5000`
   - The application will be ready to use!

## 📁 Project Structure

```
diabetes-xai-predictor/
├── diabetes_xai_predictor.html    # Standalone HTML interface
├── app.py                         # Flask web application
├── train_model.py                 # Model training script
├── requirements.txt               # Python dependencies
├── README.md                      # This file
├── diabetes.csv                   # Dataset (you need to provide this)
├── templates/                     # Flask templates (auto-created)
│   └── diabetes_xai_predictor.html
├── diabetes_model.pkl             # Trained model (auto-generated)
├── scaler.pkl                     # Feature scaler (auto-generated)
├── feature_names.json             # Feature names (auto-generated)
└── shap_explainer.pkl             # SHAP explainer (auto-generated)
```

## 🧠 Model Details

### Algorithm
- **Random Forest Classifier** with hyperparameter tuning
- **StandardScaler** for feature normalization
- **SHAP (SHapley Additive exPlanations)** for model interpretability

### Performance Metrics
- Cross-validation with 5-fold CV
- ROC-AUC scoring
- Classification report with precision, recall, and F1-score
- Feature importance analysis

### Hyperparameter Tuning
The model uses GridSearchCV to find optimal parameters:
- `n_estimators`: [50, 100, 200]
- `max_depth`: [5, 10, 15, None]
- `min_samples_split`: [2, 5, 10]
- `min_samples_leaf`: [1, 2, 4]

## 🔧 API Endpoints

### Flask Application Endpoints

- `GET /` - Main application interface
- `POST /predict` - Make diabetes prediction
- `GET /model_info` - Get model information
- `GET /health` - Health check

### Example API Usage

```python
import requests

# Make a prediction
data = {
    "Pregnancies": 3,
    "Glucose": 120,
    "BloodPressure": 72,
    "SkinThickness": 25,
    "Insulin": 100,
    "BMI": 33,
    "DiabetesPedigreeFunction": 0.4,
    "Age": 30
}

response = requests.post('http://localhost:5000/predict', json=data)
result = response.json()

print(f"Prediction: {result['prediction']}")
print(f"Probability: {result['probability']:.4f}")
print(f"Confidence: {result['confidence']:.4f}")
```

## 📈 XAI Features

### SHAP Explanations
- **Waterfall plots**: Show how each feature contributes to the prediction
- **Feature importance**: Rank features by their impact on the model
- **Local explanations**: Understand individual predictions
- **Global explanations**: Understand overall model behavior

### Risk Assessment
- **Risk levels**: Very Low, Low, Moderate, High, Very High
- **Confidence scores**: Model confidence in predictions
- **Feature contributions**: Individual feature impact on risk

## 🎨 Interface Features

### Standalone HTML
- **Responsive design**: Works on desktop, tablet, and mobile
- **Real-time predictions**: Instant results without server
- **Interactive charts**: Chart.js visualizations
- **Modern UI**: Tailwind CSS styling

### Flask Application
- **Advanced predictions**: Server-side model inference
- **SHAP integration**: Full XAI capabilities
- **API endpoints**: Programmatic access
- **Model management**: Automatic model training and loading

## 🔍 Usage Examples

### Basic Prediction
1. Enter your health metrics in the form
2. Click "Predict Diabetes Risk"
3. View the prediction result and risk level
4. Examine feature importance and SHAP explanations

### Understanding Results
- **Green indicators**: Low risk factors
- **Yellow indicators**: Moderate risk factors  
- **Red indicators**: High risk factors
- **Feature importance**: Shows which factors matter most
- **SHAP values**: Shows how each factor affects your specific prediction

## 🛠️ Customization

### Adding New Features
1. Update the `feature_names` list in the code
2. Retrain the model with the new features
3. Update the HTML form to include new input fields

### Modifying the Model
1. Edit `train_model.py` to change the algorithm
2. Adjust hyperparameters in the GridSearchCV
3. Retrain the model with `python train_model.py`

### Styling Changes
1. Modify the CSS in the HTML file
2. Update Tailwind classes for different styling
3. Customize the color scheme and layout

## 📊 Model Performance

Typical performance metrics on the Pima Indian Diabetes Dataset:
- **Accuracy**: ~75-80%
- **ROC-AUC**: ~0.80-0.85
- **Precision**: ~0.70-0.75
- **Recall**: ~0.65-0.70
- **F1-Score**: ~0.67-0.72

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Pima Indian Diabetes Dataset**: Original dataset used for training
- **SHAP**: For explainable AI capabilities
- **Scikit-learn**: For machine learning algorithms
- **Flask**: For web framework
- **Chart.js**: For interactive visualizations
- **Tailwind CSS**: For modern styling

## 📞 Support

If you encounter any issues or have questions:

1. Check the [Issues](https://github.com/your-repo/issues) page
2. Create a new issue with detailed information
3. Contact the maintainers

## 🔮 Future Enhancements

- [ ] Support for multiple datasets
- [ ] Advanced model ensemble techniques
- [ ] Real-time data integration
- [ ] Mobile app development
- [ ] Multi-language support
- [ ] Advanced visualization options
- [ ] Model versioning and A/B testing

---

**⚠️ Medical Disclaimer**: This tool is for educational and research purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment. Always consult with qualified healthcare professionals for medical decisions.

