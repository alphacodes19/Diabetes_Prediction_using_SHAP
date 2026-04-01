def predict_diabetes(features):
    """Make diabetes prediction"""
    try:
        # Convert to numpy array and reshape
        features_array = np.array(features).reshape(1, -1)
        
        # Scale features
        features_scaled = scaler.transform(features_array)
        
        # Make prediction
        prediction = int(model.predict(features_scaled)[0])
        probability = float(model.predict_proba(features_scaled)[0][1])
        confidence = float(max(model.predict_proba(features_scaled)[0]))

        # ---------------- Risk Score ----------------
        risk_percent = round(probability * 100, 1)
        health_score = round(100 - risk_percent, 1)

        if risk_percent < 30:
            risk_level = 'Low'
            risk_color = 'green'
        elif risk_percent < 50:
            risk_level = 'Moderate'
            risk_color = 'yellow'
        elif risk_percent < 70:
            risk_level = 'High'
            risk_color = 'orange'
        else:
            risk_level = 'Very High'
            risk_color = 'red'

        # ---------------- Multi-condition Panel ----------------
        bmi = float(features[2])        # BMI index
        systolic = float(features[4])   # Systolic_BP index

        if bmi < 25:
            obesity_risk = 'Normal'
            obesity_color = 'green'
        elif bmi < 30:
            obesity_risk = 'Overweight'
            obesity_color = 'yellow'
        else:
            obesity_risk = 'Obese'
            obesity_color = 'red'

        if systolic < 120:
            hypertension_risk = 'Normal'
            hypertension_color = 'green'
        elif systolic < 140:
            hypertension_risk = 'Elevated'
            hypertension_color = 'yellow'
        else:
            hypertension_risk = 'High'
            hypertension_color = 'red'

        result = {
            'prediction': prediction,
            'probability': probability,
            'confidence': confidence,
            'risk_percent': risk_percent,
            'health_score': health_score,
            'risk_level': risk_level,
            'risk_color': risk_color,
            'obesity_risk': obesity_risk,
            'obesity_color': obesity_color,
            'hypertension_risk': hypertension_risk,
            'hypertension_color': hypertension_color
        }

        return result

    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return None