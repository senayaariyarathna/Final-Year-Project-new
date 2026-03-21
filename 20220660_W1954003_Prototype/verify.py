# import pickle
# import json
# import os

# # --- Configurations ---
# MODEL_PATH = 'model.pkl'


# # --- Global Variables for Model and Data ---
# model = None
# team_stats_db = {}
# db_lower_map = {} # New helper for case-insensitive lookup

# # --- Load Assets ---
# try:
#     # 1. Load the Trained XGBoost Model
#     if os.path.exists(MODEL_PATH):
#         with open(MODEL_PATH, 'rb') as f:
#             model = pickle.load(f)
#         print(f"SUCCESS: Loaded model from {MODEL_PATH}")
#     else:
#         print(f"ERROR: {MODEL_PATH} not found. Ensure the file exists.")


# except Exception as e:
#     print(f"CRITICAL ERROR during startup loading: {e}")
