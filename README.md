💉 Diabetes Prediction App

An AI-powered Diabetes Prediction System built using Deep Learning (TensorFlow/Keras) and deployed with Streamlit.
The app predicts whether a person is Diabetic or Non-Diabetic based on key medical indicators.

⚠️ Disclaimer: This application is for educational purposes only and does not replace professional medical diagnosis.

🚀 Features
🧠 Deep Learning Model

Trained using TensorFlow / Keras

Uses scaled medical features

Binary classification (Diabetic / Non-Diabetic)

📊 Medical Parameters Input

Pregnancies

Glucose Level

Blood Pressure

Skin Thickness

Insulin Level

BMI

Diabetes Pedigree Function

Age

🎨 Modern Dark UI

Animated pulse effect

Dark-mode medical theme

Clean prediction result cards

Responsive multi-column layout

⚡ Real-Time Prediction

Scales input using pre-trained StandardScaler

Predicts instantly

Clear health guidance message

🛠️ Tech Stack
Category	Tools
Language	Python
Frontend	Streamlit
Model	TensorFlow / Keras
Preprocessing	Scikit-learn
Model Storage	.keras, .pkl
Styling	HTML & CSS
📂 Project Structure
Diabetes-Prediction-App/
│
├── app.py                     # Streamlit application
├── diabetes_model.keras       # Trained deep learning model
├── scaler.pkl                 # Feature scaler
├── README.md                  # Documentation
└── requirements.txt           # Dependencies

⚙️ Installation & Setup
1️⃣ Clone the Repository
git clone https://github.com/your-username/Diabetes-Prediction-App.git
cd Diabetes-Prediction-App

2️⃣ Install Dependencies
pip install -r requirements.txt

3️⃣ Run the App
streamlit run app.py

📦 Required Python Packages
streamlit
numpy
tensorflow
scikit-learn
pickle-mixin

🧠 How It Works

User enters medical values

Data is scaled using a saved StandardScaler

Pre-trained neural network predicts diabetes probability

Prediction threshold:

>= 0.5 → Diabetic

< 0.5 → Non-Diabetic

Result is displayed with health guidance

📊 Model Output
Prediction	Meaning
Diabetic	High likelihood of diabetes
Non-Diabetic	Low likelihood of diabetes
⚠️ Medical Disclaimer

This tool does not diagnose disease

Results are probabilistic

Always consult a qualified healthcare professional

Do not rely solely on AI predictions for medical decisions



⭐ Support

If you like this project:

⭐ Star the repository

🍴 Fork & improve

💬 Share feedback
