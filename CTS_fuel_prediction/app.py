# app.py
# --- Import necessary libraries ---
from flask import Flask, request, jsonify, render_template, redirect, url_for, flash
from flask_cors import CORS
from flask_login import LoginManager, UserMixin, login_user, logout_user, login_required, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from sqlalchemy import create_engine, text, inspect
from urllib.parse import quote_plus
import pandas as pd
import joblib # Library to load the saved model
import re

# --- Flask App Initialization and Configuration ---
app = Flask(__name__)
app.secret_key = 'a-very-secret-key-for-flask-sessions'
CORS(app)

# --- Database Configuration ---
USER = "root"
PASSWORD = "Lohith@123" # Make sure this is correct
HOST = "localhost"
PORT = 3306
DATABASE = "cts"
encoded_password = quote_plus(PASSWORD)
db_url = f"mysql+pymysql://{USER}:{encoded_password}@{HOST}:{PORT}/{DATABASE}"
engine = create_engine(db_url)

# --- Load the Pre-trained Model ---
try:
    model_payload = joblib.load('trained_blend_model.joblib')
    model = model_payload['model']
    feature_columns = model_payload['feature_columns']
    target_columns = model_payload['target_columns']
    print("✅ Pre-trained model 'trained_blend_model.joblib' loaded successfully.")
except FileNotFoundError:
    print("❌ FATAL ERROR: 'trained_blend_model.joblib' not found.")
    print("Please run 'python train_model.py' first to create the model file.")
    exit()

# --- User Authentication Setup (Flask-Login) ---
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'

class User(UserMixin):
    def __init__(self, id, username):
        self.id = id
        self.username = username

@login_manager.user_loader
def load_user(user_id):
    try:
        with engine.connect() as conn:
            result = conn.execute(text("SELECT id, username FROM users WHERE id = :id"), {"id": user_id}).fetchone()
            if result:
                return User(id=result[0], username=result[1])
    except Exception as e:
        print(f"Error loading user: {e}")
    return None

# --- Database Table Creation ---
def create_tables():
    with engine.connect() as conn:
        if not inspect(engine).has_table("users"):
            conn.execute(text("""
                CREATE TABLE users (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    username VARCHAR(150) UNIQUE NOT NULL,
                    password VARCHAR(255) NOT NULL
                );
            """))
            print("✅ 'users' table created.")

# --- Web Page Routes (HTML Rendering) ---
@app.route('/')
def index():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    # Login logic remains the same
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        with engine.connect() as conn:
            result = conn.execute(text("SELECT id, password FROM users WHERE username = :username"), {"username": username}).fetchone()
        
        if result and check_password_hash(result[1], password):
            user = User(id=result[0], username=username)
            login_user(user)
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    # Signup logic remains the same
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        if len(password) < 8 or not re.search("[a-z]", password) or not re.search("[A-Z]", password) or not re.search("[0-9]", password) or not re.search("[!@#$%^&*]", password):
            flash('Password does not meet the requirements.')
            return redirect(url_for('signup'))
        hashed_password = generate_password_hash(password, method='pbkdf2:sha256')
        try:
            with engine.connect() as conn:
                conn.execute(text("INSERT INTO users (username, password) VALUES (:username, :password)"), 
                             {"username": username, "password": hashed_password})
                conn.commit()
            flash('Account created successfully! Please log in.')
            return redirect(url_for('login'))
        except Exception as e:
            if 'Duplicate entry' in str(e):
                flash('Username already exists.')
            else:
                flash('An error occurred. Please try again.')
            return redirect(url_for('signup'))
    return render_template('signup.html')

@app.route('/dashboard')
@login_required
def dashboard():
    return render_template('index.html', username=current_user.username)

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# --- API Endpoints for ML Workflow ---

@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if 'file' not in request.files:
        return jsonify({"error": "No file part in the request"}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    try:
        test_df = pd.read_csv(file)
        
        # Ensure all required feature columns are present
        if not all(col in test_df.columns for col in feature_columns):
            missing = [col for col in feature_columns if col not in test_df.columns]
            return jsonify({"error": f"Test file is missing required columns: {', '.join(missing)}"}), 400
            
        X_test = test_df[feature_columns]
        test_predictions = model.predict(X_test)

        # Save results to a user-specific table
        results_df = pd.DataFrame(test_predictions, columns=target_columns)
        results_df.insert(0, 'ID', test_df['ID'])
        results_table = f"user_{current_user.id}_results"
        
        with engine.connect() as conn:
            results_df.to_sql(results_table, con=conn, index=False, if_exists='replace')
            conn.commit()
        
        return jsonify({"message": "Prediction successful! Results are now available."})

    except Exception as e:
        return jsonify({"error": f"An error occurred during prediction: {str(e)}"}), 500

@app.route('/results', methods=['GET'])
@login_required
def get_results():
    results_table = f"user_{current_user.id}_results"
    try:
        with engine.connect() as conn:
            if not inspect(engine).has_table(results_table):
                return jsonify({"error": "No results found. Please upload a test file and predict first."}), 404
            
            results_df = pd.read_sql(f"SELECT * FROM {results_table} LIMIT 100", con=conn)
        return jsonify(results_df.to_dict(orient='records'))
    except Exception as e:
        return jsonify({"error": f"An error occurred: {str(e)}"}), 500

# --- Main Execution ---
if __name__ == '__main__':
    create_tables()
    app.run(host='0.0.0.0', port=5000, debug=True)
