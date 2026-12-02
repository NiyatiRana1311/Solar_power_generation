# Solar power dashboard

Folder layout (put this folder next to `dataset` and `models`):

    project/
      dataset/     featured_data.csv, clean_data.csv, test_predictions.csv, ...
      models/      model_xgboost.joblib, model_config.joblib, evaluation_results.csv, error_vs_hours_ahead.csv
      dashboard/   app.py, common.py, views/, assets/, .streamlit/

Run from inside the dashboard folder so the theme in `.streamlit/config.toml` is used:

    pip install -r requirements.txt
    streamlit run app.py
