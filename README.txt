HR ATTRITION PREDICTOR - run in Anaconda Prompt

1. Unzip, then:   cd path\to\hr_attrition_app
2. conda create -n attrition python=3.12 -y
3. conda activate attrition
4. pip install -r requirements.txt
5. streamlit run app.py

To retrain the upgraded model and regenerate attrition_model.pkl + model_report.json:
   python train_model.py
(Legacy gradient_boosting_model.pkl and build_preprocessor.py are preserved.)
