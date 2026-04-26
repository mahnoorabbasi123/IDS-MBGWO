
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog, Frame, Label, Button
import threading
import time
from datetime import datetime, timedelta
import warnings
import os
import sys

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================
# DATA CLEANING & PREPROCESSING CLASS
# ============================================================

class DataPreprocessor:
    """
    Complete data cleaning and preprocessing pipeline
    Handles: missing values, infinity, categorical encoding, scaling, low variance
    """
    
    def __init__(self):
        self.cleaning_stats = {}
        self.feature_names = []
        
    def clean_and_preprocess(self, df, target_col=None):
        """Main cleaning pipeline"""
        print("\n" + "="*60)
        print("DATA CLEANING & PREPROCESSING")
        print("="*60)
        
        original_shape = df.shape
        self.cleaning_stats['original_shape'] = original_shape
        self.cleaning_stats['steps'] = []
        
        # Step 1: Remove duplicates
        before = len(df)
        df = df.drop_duplicates()
        removed = before - len(df)
        if removed > 0:
            self.cleaning_stats['steps'].append(f"Removed {removed} duplicate rows")
        
        # Step 2: Identify target
        if target_col is None:
            for col in ['label', 'Label', 'attack', 'Attack', 'type', 'Type', 'class', 'Class']:
                if col in df.columns:
                    target_col = col
                    break
            if target_col is None:
                target_col = df.columns[-1]
        
        y = df[target_col].copy()
        X = df.drop(columns=[target_col]).copy()
        
        # Step 3: Remove all-NaN columns
        nan_cols = X.columns[X.isna().all()].tolist()
        if nan_cols:
            X = X.drop(columns=nan_cols)
            self.cleaning_stats['steps'].append(f"Removed {len(nan_cols)} all-NaN columns")
        
        # Step 4: Remove constant columns
        const_cols = [c for c in X.columns if X[c].nunique(dropna=True) <= 1]
        if const_cols:
            X = X.drop(columns=const_cols)
            self.cleaning_stats['steps'].append(f"Removed {len(const_cols)} constant columns")
        
        # Step 5: Handle target
        y = y.fillna(y.mode()[0] if not y.mode().empty else 'normal')
        self.target_encoder = LabelEncoder()
        y_encoded = self.target_encoder.fit_transform(y.astype(str))
        
        # Step 6: Encode categorical features
        cat_cols = X.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            X[col] = X[col].fillna('Unknown')
            X[col] = LabelEncoder().fit_transform(X[col].astype(str))
        if len(cat_cols) > 0:
            self.cleaning_stats['steps'].append(f"Encoded {len(cat_cols)} categorical columns")
        
        # Step 7: Convert to numeric
        for col in X.columns:
            X[col] = pd.to_numeric(X[col], errors='coerce')
        
        # Step 8: Handle Inf
        inf_count = np.isinf(X.values).sum()
        X = X.replace([np.inf, -np.inf], np.nan)
        if inf_count > 0:
            self.cleaning_stats['steps'].append(f"Replaced {inf_count} infinity values")
        
        # Step 9: Impute missing values
        missing = X.isna().sum().sum()
        if missing > 0:
            imputer = SimpleImputer(strategy='median')
            X_imputed = imputer.fit_transform(X)
            X = pd.DataFrame(X_imputed, columns=X.columns)
            self.cleaning_stats['steps'].append(f"Imputed {missing} missing values (median)")
        
        # Final NaN check
        X = X.fillna(0)
        
        # Step 10: Remove low variance features
        selector = VarianceThreshold(threshold=0.0001)
        X_array = selector.fit_transform(X)
        kept = selector.get_support()
        removed_lv = sum(~kept)
        if removed_lv > 0:
            self.cleaning_stats['steps'].append(f"Removed {removed_lv} low-variance features")
        
        X = pd.DataFrame(X_array, columns=X.columns[kept])
        self.feature_names = X.columns.tolist()
        
        # Step 11: Scale
        self.scaler = RobustScaler()
        X_scaled = self.scaler.fit_transform(X)
        X_scaled = np.nan_to_num(X_scaled, nan=0.0, posinf=1e10, neginf=-1e10)
        
        # Final validation
        assert not np.isnan(X_scaled).any(), "CRITICAL: NaN still present!"
        assert not np.isinf(X_scaled).any(), "CRITICAL: Inf still present!"
        
        final_shape = X_scaled.shape
        self.cleaning_stats['final_shape'] = final_shape
        self.cleaning_stats['n_classes'] = len(self.target_encoder.classes_)
        self.cleaning_stats['classes'] = list(self.target_encoder.classes_)
        
        print(f"Original: {original_shape} → Final: {final_shape}")
        print("Data is CLEAN ✓")
        
        return X_scaled.astype(np.float32), y_encoded.astype(np.int32)


# ============================================================
# MODIFIED BINARY GREY WOLF OPTIMIZATION (MBGWO)
# ============================================================

class MBGWO:
    """
    Modified Binary Grey Wolf Optimization for Feature Selection
    
    Based on the hunting behavior of grey wolves:
    - Alpha (α): Best solution (leader)
    - Beta (β): Second best
    - Delta (δ): Third best
    - Omega (ω): Rest of the pack
    
    Binary conversion uses sigmoid transfer function:
    P(x) = 1 / (1 + e^(-x))
    """
    
    def __init__(self, n_wolves=8, max_iter=20, alpha_weight=0.3, patience=5):
        self.n_wolves = n_wolves
        self.max_iter = max_iter
        self.alpha_weight = alpha_weight
        self.patience = patience
        
        # Results
        self.convergence_curve = []
        self.selected_features_indices = []
        self.execution_time = 0
        self.iteration_history = []
        
    def _sigmoid(self, x):
        """Safe sigmoid transfer function"""
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))
    
    def _fitness(self, X, y, selected):
        """Multi-objective fitness: accuracy - weight * (features/total)"""
        n_selected = np.sum(selected)
        if n_selected == 0:
            return -1.0, 0.0, 0
        
        X_sel = X[:, selected == 1]
        
        # Subsample for speed
        n = min(3000, len(y))
        idx = np.random.choice(len(y), n, replace=False)
        
        try:
            clf = RandomForestClassifier(n_estimators=30, max_depth=5, random_state=42, n_jobs=-1)
            X_tr, X_v, y_tr, y_v = train_test_split(X_sel[idx], y[idx], test_size=0.3, random_state=42)
            clf.fit(X_tr, y_tr)
            acc = accuracy_score(y_v, clf.predict(X_v))
        except:
            acc = 0.0
        
        fitness = acc - self.alpha_weight * (n_selected / X.shape[1])
        return fitness, acc, n_selected
    
    def fit(self, X, y, progress_callback=None):
        """Execute MBGWO algorithm"""
        start_time = time.time()
        X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        y = np.asarray(y, dtype=np.int32)
        
        n_features = X.shape[1]
        
        # Initialize wolf positions (binary)
        positions = np.random.randint(0, 2, size=(self.n_wolves, n_features))
        
        # Alpha, Beta, Delta
        alpha_pos = np.zeros(n_features, dtype=int)
        beta_pos = np.zeros(n_features, dtype=int)
        delta_pos = np.zeros(n_features, dtype=int)
        
        alpha_score = -np.inf
        beta_score = -np.inf
        delta_score = -np.inf
        
        self.convergence_curve = []
        self.iteration_history = []
        no_improve = 0
        
        for iteration in range(self.max_iter):
            # Evaluate all wolves
            for i in range(self.n_wolves):
                fitness, acc, n_feats = self._fitness(X, y, positions[i])
                
                if fitness > alpha_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = alpha_score, alpha_pos.copy()
                    alpha_score, alpha_pos = fitness, positions[i].copy()
                    no_improve = 0
                elif fitness > beta_score:
                    delta_score, delta_pos = beta_score, beta_pos.copy()
                    beta_score, beta_pos = fitness, positions[i].copy()
                elif fitness > delta_score:
                    delta_score, delta_pos = fitness, positions[i].copy()
            
            self.convergence_curve.append(alpha_score)
            self.iteration_history.append({
                'iter': iteration + 1,
                'fitness': alpha_score,
                'accuracy': acc,
                'n_features': n_feats
            })
            
            # Early stopping
            no_improve += 1
            if no_improve >= self.patience and iteration > 5:
                break
            
            # Update parameter 'a'
            a = 2 - iteration * (2 / self.max_iter)
            
            # Update positions
            for i in range(self.n_wolves):
                for j in range(n_features):
                    # Alpha influence
                    r1, r2 = np.random.random(2)
                    A1, C1 = 2*a*r1 - a, 2*r2
                    X1 = alpha_pos[j] - A1 * abs(C1 * alpha_pos[j] - positions[i][j])
                    
                    # Beta influence
                    r1, r2 = np.random.random(2)
                    A2, C2 = 2*a*r1 - a, 2*r2
                    X2 = beta_pos[j] - A2 * abs(C2 * beta_pos[j] - positions[i][j])
                    
                    # Delta influence
                    r1, r2 = np.random.random(2)
                    A3, C3 = 2*a*r1 - a, 2*r2
                    X3 = delta_pos[j] - A3 * abs(C3 * delta_pos[j] - positions[i][j])
                    
                    # Weighted average + sigmoid
                    X_new = (X1 + X2 + X3) / 3
                    prob = self._sigmoid(X_new)
                    
                    # Mutation (5%)
                    if np.random.random() < 0.05:
                        prob = np.random.random()
                    
                    positions[i][j] = 1 if prob >= 0.5 else 0
            
            if progress_callback:
                progress_callback(iteration + 1, self.max_iter, alpha_score, acc, n_feats)
        
        self.selected_features_indices = np.where(alpha_pos == 1)[0]
        self.execution_time = time.time() - start_time
        
        return self
    
    def transform(self, X):
        """Transform data using selected features"""
        X = np.nan_to_num(np.asarray(X, dtype=np.float32), nan=0.0)
        if len(self.selected_features_indices) == 0:
            return X
        return X[:, self.selected_features_indices]


# ============================================================
# IDS EVALUATOR
# ============================================================

class IDSEvaluator:
    """Complete IDS evaluation system"""
    
    def __init__(self):
        self.preprocessor = DataPreprocessor()
        self.mbgwo = None
        
        # Data
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.X_train_sel = None
        self.X_test_sel = None
        
        # Results
        self.svm_results = {}
        self.rf_results = {}
        self.comparison = {}
        self.timings = {}
        
    def load_data(self, file_path):
        """Load and preprocess dataset"""
        try:
            t0 = time.time()
            
            # Load file
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path, low_memory=False)
            elif file_path.endswith('.txt'):
                df = pd.read_csv(file_path, sep='\t', low_memory=False)
            else:
                df = pd.read_csv(file_path, low_memory=False)
            
            # Clean and preprocess
            X_clean, y_clean = self.preprocessor.clean_and_preprocess(df)
            
            # Split
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X_clean, y_clean, test_size=0.3, random_state=42, stratify=y_clean
            )
            
            self.timings['preprocessing'] = time.time() - t0
            
            return True, self.preprocessor.cleaning_stats
            
        except Exception as e:
            return False, str(e)
    
    def run_mbgwo(self, n_wolves=8, max_iter=20, progress_callback=None):
        """Run MBGWO feature selection"""
        t0 = time.time()
        
        self.mbgwo = MBGWO(n_wolves=n_wolves, max_iter=max_iter)
        self.mbgwo.fit(self.X_train, self.y_train, progress_callback)
        
        self.X_train_sel = self.mbgwo.transform(self.X_train)
        self.X_test_sel = self.mbgwo.transform(self.X_test)
        
        self.timings['mbgwo'] = time.time() - t0
        
        return len(self.mbgwo.selected_features_indices)
    
    def train_models(self, max_svm_samples=10000):
        """Train SVM and Random Forest"""
        
        # --- SVM ---
        t0 = time.time()
        n_train = self.X_train_sel.shape[0]
        
        if n_train > max_svm_samples:
            idx = np.random.choice(n_train, max_svm_samples, replace=False)
            X_svm = self.X_train_sel[idx]
            y_svm = self.y_train[idx]
            sampled = True
        else:
            X_svm = self.X_train_sel
            y_svm = self.y_train
            sampled = False
        
        # Use LinearSVC for speed
        try:
            svm = LinearSVC(C=1.0, max_iter=2000, random_state=42, dual=False)
            svm.fit(X_svm, y_svm)
        except:
            svm = SVC(kernel='rbf', C=1.0, random_state=42)
            svm.fit(X_svm, y_svm)
        
        svm_time = time.time() - t0
        y_pred_svm = svm.predict(self.X_test_sel)
        
        self.svm_results = {
            'accuracy': accuracy_score(self.y_test, y_pred_svm),
            'precision': precision_score(self.y_test, y_pred_svm, average='weighted', zero_division=0),
            'recall': recall_score(self.y_test, y_pred_svm, average='weighted', zero_division=0),
            'f1_score': f1_score(self.y_test, y_pred_svm, average='weighted', zero_division=0),
            'cm': confusion_matrix(self.y_test, y_pred_svm),
            'train_time': svm_time,
            'sampled': sampled
        }
        
        # --- Random Forest ---
        t0 = time.time()
        
        rf = RandomForestClassifier(
            n_estimators=100, max_depth=15, random_state=42,
            n_jobs=-1, min_samples_split=5
        )
        rf.fit(self.X_train_sel, self.y_train)
        rf_time = time.time() - t0
        
        y_pred_rf = rf.predict(self.X_test_sel)
        
        self.rf_results = {
            'accuracy': accuracy_score(self.y_test, y_pred_rf),
            'precision': precision_score(self.y_test, y_pred_rf, average='weighted', zero_division=0),
            'recall': recall_score(self.y_test, y_pred_rf, average='weighted', zero_division=0),
            'f1_score': f1_score(self.y_test, y_pred_rf, average='weighted', zero_division=0),
            'cm': confusion_matrix(self.y_test, y_pred_rf),
            'train_time': rf_time,
            'feature_importance': rf.feature_importances_
        }
        
        # --- Comparison ---
        self.comparison = self._compare()
        
        return self.svm_results, self.rf_results
    
    def _compare(self):
        """Compare models"""
        comp = {}
        for m in ['accuracy', 'precision', 'recall', 'f1_score']:
            sv = self.svm_results[m]
            rv = self.rf_results[m]
            comp[m] = {'svm': sv, 'rf': rv, 'winner': 'SVM' if sv >= rv else 'RF'}
        
        svm_wins = sum(1 for m in comp if comp[m]['winner'] == 'SVM')
        rf_wins = sum(1 for m in comp if comp[m]['winner'] == 'RF')
        comp['overall'] = 'SVM' if svm_wins >= rf_wins else 'Random Forest'
        
        return comp


# ============================================================
# GUI APPLICATION WITH EMBEDDED PLOTS
# ============================================================

class IDSApplication:
    """Main GUI Application with real-time plots"""
    
    def __init__(self, root):
        self.root = root
        self.root.title(" IDS with MBGWO - ITC411 Cybersecurity Assignment")
        self.root.geometry("1400x900")
        self.root.configure(bg='#0d1117')
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)
        
        self.evaluator = IDSEvaluator()
        self.running = False
        self.start_time = None
        self.plots = {}
        
        self.setup_ui()
        
    def setup_ui(self):
        """Setup complete UI"""
        
        # ===== TOP HEADER =====
        header = tk.Frame(self.root, bg='#161b22', height=60)
        header.pack(fill=tk.X)
        header.pack_propagate(False)
        
        tk.Label(header, text="🔒 Intrusion Detection System with Modified Binary Grey Wolf Optimization",
                font=('Segoe UI', 16, 'bold'), fg='#58a6ff', bg='#161b22').pack(pady=15)
        
        # ===== MAIN CONTENT =====
        main = tk.Frame(self.root, bg='#0d1117')
        main.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # ----- LEFT PANEL (Controls) -----
        self.setup_left_panel(main)
        
        # ----- RIGHT PANEL (Results & Plots) -----
        self.setup_right_panel(main)
        
        # ===== STATUS BAR =====
        self.setup_status_bar()
        
    def setup_left_panel(self, parent):
        """Setup control panel"""
        left = tk.Frame(parent, bg='#161b22', width=350)
        left.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 5))
        left.pack_propagate(False)
        
        # --- Data Section ---
        data_frame = tk.LabelFrame(left, text="📁 Data Source", font=('Segoe UI', 11, 'bold'),
                                   fg='#58a6ff', bg='#21262d', bd=2, relief=tk.RIDGE)
        data_frame.pack(fill=tk.X, padx=10, pady=8)
        
        self.btn_load = tk.Button(data_frame, text=" Load ToN-IoT Dataset", 
                                  command=self.load_dataset,
                                  bg='#238636', fg='white', font=('Segoe UI', 11, 'bold'),
                                  padx=10, pady=8, cursor='hand2',
                                  activebackground='#2ea043', relief=tk.RAISED)
        self.btn_load.pack(pady=8, padx=15, fill=tk.X)
        
        self.lbl_data_status = tk.Label(data_frame, text="No data loaded", 
                                        fg='#f85149', bg='#21262d', font=('Segoe UI', 9))
        self.lbl_data_status.pack(pady=5)
        
        self.lbl_data_info = tk.Label(data_frame, text="", 
                                      fg='#8b949e', bg='#21262d', font=('Segoe UI', 8),
                                      justify=tk.LEFT)
        self.lbl_data_info.pack(pady=5, padx=10, anchor=tk.W)
        
        # --- MBGWO Parameters ---
        param_frame = tk.LabelFrame(left, text=" MBGWO Parameters", font=('Segoe UI', 11, 'bold'),
                                    fg='#58a6ff', bg='#21262d', bd=2, relief=tk.RIDGE)
        param_frame.pack(fill=tk.X, padx=10, pady=8)
        
        # Wolves
        tk.Label(param_frame, text="Number of Wolves:", fg='#c9d1d9', bg='#21262d',
                font=('Segoe UI', 10)).pack(anchor=tk.W, padx=15, pady=(8,0))
        self.wolves_var = tk.IntVar(value=5)
        self.scale_wolves = tk.Scale(param_frame, from_=3, to=15, variable=self.wolves_var,
                                     orient=tk.HORIZONTAL, bg='#30363d', fg='#c9d1d9',
                                     troughcolor='#21262d', length=280, 
                                     highlightthickness=0, borderwidth=0)
        self.scale_wolves.pack(padx=15)
        
        # Iterations
        tk.Label(param_frame, text="Max Iterations:", fg='#c9d1d9', bg='#21262d',
                font=('Segoe UI', 10)).pack(anchor=tk.W, padx=15, pady=(8,0))
        self.iter_var = tk.IntVar(value=10)
        self.scale_iter = tk.Scale(param_frame, from_=5, to=30, variable=self.iter_var,
                                   orient=tk.HORIZONTAL, bg='#30363d', fg='#c9d1d9',
                                   troughcolor='#21262d', length=280,
                                   highlightthickness=0, borderwidth=0)
        self.scale_iter.pack(padx=15)
        
        # SVM samples
        tk.Label(param_frame, text="SVM Max Samples:", fg='#c9d1d9', bg='#21262d',
                font=('Segoe UI', 10)).pack(anchor=tk.W, padx=15, pady=(8,0))
        self.svm_var = tk.IntVar(value=10000)
        tk.Scale(param_frame, from_=1000, to=50000, variable=self.svm_var,
                orient=tk.HORIZONTAL, bg='#30363d', fg='#c9d1d9',
                troughcolor='#21262d', length=280,
                highlightthickness=0, borderwidth=0).pack(padx=15)
        
        # --- Run Button ---
        self.btn_run = tk.Button(left, text="🚀 RUN IDS ANALYSIS", 
                                 command=self.run_analysis,
                                 bg='#da3633', fg='white', font=('Segoe UI', 14, 'bold'),
                                 padx=20, pady=12, cursor='hand2',
                                 activebackground='#f85149', relief=tk.RAISED,
                                 state=tk.DISABLED)
        self.btn_run.pack(pady=15, padx=15, fill=tk.X)
        
        # --- Stop Button ---
        self.btn_stop = tk.Button(left, text="⏹ STOP", 
                                  command=self.stop_analysis,
                                  bg='#21262d', fg='#f85149', font=('Segoe UI', 10),
                                  padx=10, pady=5, cursor='hand2',
                                  state=tk.DISABLED)
        self.btn_stop.pack(pady=5, padx=15, fill=tk.X)
        
        # --- Progress ---
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(left, variable=self.progress_var, 
                                            maximum=100, mode='determinate')
        self.progress_bar.pack(fill=tk.X, padx=15, pady=8)
        
        self.lbl_progress = tk.Label(left, text="Ready", 
                                     fg='#8b949e', bg='#161b22', font=('Segoe UI', 9))
        self.lbl_progress.pack()
        
        # --- Save Results Button ---
        self.btn_save = tk.Button(left, text=" Save All Results", 
                                  command=self.save_results,
                                  bg='#1f6feb', fg='white', font=('Segoe UI', 10),
                                  padx=10, pady=5, cursor='hand2',
                                  state=tk.DISABLED)
        self.btn_save.pack(pady=10, padx=15, fill=tk.X)
        
    def setup_right_panel(self, parent):
        """Setup results panel with embedded plots"""
        right = tk.Frame(parent, bg='#0d1117')
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # --- Top: Results Text ---
        text_frame = tk.LabelFrame(right, text=" Analysis Output", font=('Segoe UI', 11, 'bold'),
                                   fg='#58a6ff', bg='#161b22', bd=2, relief=tk.RIDGE)
        text_frame.pack(fill=tk.BOTH, expand=False, padx=5, pady=5, ipady=0)
        
        # Use a smaller text area
        self.results_text = scrolledtext.ScrolledText(
            text_frame, wrap=tk.WORD, bg='#0d1117', fg='#c9d1d9',
            font=('Consolas', 9), insertbackground='#58a6ff',
            relief=tk.FLAT, height=15
        )
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)
        
        # Configure text tags
        for tag, color in [('success', '#3fb950'), ('error', '#f85149'), 
                          ('warning', '#d2991d'), ('info', '#58a6ff'),
                          ('header', '#bc8cff'), ('metric', '#79c0ff'),
                          ('time', '#7ee787')]:
            self.results_text.tag_configure(tag, foreground=color)
        self.results_text.tag_configure('header', font=('Consolas', 11, 'bold'))
        
        # --- Bottom: Plot Area (Notebook with tabs) ---
        plot_frame = tk.LabelFrame(right, text="📈 Visualizations", font=('Segoe UI', 11, 'bold'),
                                   fg='#58a6ff', bg='#161b22', bd=2, relief=tk.RIDGE)
        plot_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Create notebook for multiple plots
        self.plot_notebook = ttk.Notebook(plot_frame)
        self.plot_notebook.pack(fill=tk.BOTH, expand=True, padx=3, pady=3)
        
        # Create tabs for different plots
        self.plot_tabs = {}
        tab_names = [
            'Convergence', 'Performance', 'Confusion Matrix', 
            'Feature Importance', 'Feature Reduction', 'Timing'
        ]
        
        for name in tab_names:
            frame = tk.Frame(self.plot_notebook, bg='#0d1117')
            self.plot_notebook.add(frame, text=name)
            self.plot_tabs[name] = frame
        
        # Style the notebook
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('TNotebook', background='#161b22', borderwidth=0)
        style.configure('TNotebook.Tab', background='#21262d', foreground='#8b949e',
                       padding=[15, 5], font=('Segoe UI', 9))
        style.map('TNotebook.Tab', background=[('selected', '#30363d')],
                 foreground=[('selected', '#58a6ff')])
        
    def setup_status_bar(self):
        """Setup status bar"""
        status = tk.Frame(self.root, bg='#161b22', height=28)
        status.pack(fill=tk.X, side=tk.BOTTOM)
        status.pack_propagate(False)
        
        self.lbl_status = tk.Label(status, text=" Ready", 
                                   fg='#c9d1d9', bg='#161b22', 
                                   font=('Segoe UI', 9), anchor=tk.W)
        self.lbl_status.pack(side=tk.LEFT, padx=15)
        
        self.lbl_timer = tk.Label(status, text="", 
                                  fg='#58a6ff', bg='#161b22', 
                                  font=('Segoe UI', 9))
        self.lbl_timer.pack(side=tk.RIGHT, padx=15)
        
    def log(self, msg, tag=None):
        """Log message to results"""
        ts = datetime.now().strftime("%H:%M:%S")
        self.results_text.insert(tk.END, f"[{ts}] {msg}\n", tag)
        self.results_text.see(tk.END)
        self.root.update_idletasks()
    
    def update_progress(self, value, text):
        """Update progress bar"""
        self.progress_var.set(value)
        self.lbl_progress.config(text=text)
        self.root.update_idletasks()
    
    def update_timer(self):
        """Update timer display"""
        if self.start_time:
            elapsed = time.time() - self.start_time
            self.lbl_timer.config(text=f"⏱ {timedelta(seconds=int(elapsed))}")
    
    def load_dataset(self):
        """Load dataset from file"""
        file_path = filedialog.askopenfilename(
            title="Select ToN-IoT Dataset",
            filetypes=[("CSV files", "*.csv"), ("Text files", "*.txt"), ("All files", "*.*")]
        )
        
        if not file_path:
            return
        
        self.log("="*60, 'header')
        self.log(" Loading dataset...", 'info')
        self.update_progress(10, "Loading and cleaning...")
        
        success, result = self.evaluator.load_data(file_path)
        
        if success:
            stats = result
            self.log(f" Data loaded successfully!", 'success')
            self.log(f"   Original: {stats['original_shape']}", 'info')
            self.log(f"   Final: {stats['final_shape']}", 'info')
            self.log(f"   Classes: {stats['n_classes']} - {stats['classes']}", 'info')
            
            for step in stats.get('steps', []):
                self.log(f"   • {step}", 'info')
            
            self.lbl_data_status.config(text=f" {os.path.basename(file_path)}", fg='#3fb950')
            self.lbl_data_info.config(
                text=f"Samples: {stats['final_shape'][0]:,}\nFeatures: {stats['final_shape'][1]}\nClasses: {stats['n_classes']}"
            )
            self.btn_run.config(state=tk.NORMAL)
            self.lbl_status.config(text=" Data Ready")
        else:
            self.log(f" Error: {result}", 'error')
            self.lbl_data_status.config(text=" Error loading", fg='#f85149')
        
        self.update_progress(0, "Ready")
    
    def stop_analysis(self):
        """Stop running analysis"""
        self.running = False
        self.log("⏹ Stopping analysis...", 'warning')
        self.lbl_status.config(text=" Stopped")
        self.update_progress(0, "Stopped")
        self.btn_stop.config(state=tk.DISABLED)
    
    def run_analysis(self):
        """Run complete analysis"""
        if self.evaluator.X_train is None:
            messagebox.showwarning("No Data", "Please load a dataset first!")
            return
        
        self.running = True
        self.btn_run.config(state=tk.DISABLED)
        self.btn_stop.config(state=tk.NORMAL)
        self.btn_load.config(state=tk.DISABLED)
        
        # Clear previous results
        self.results_text.delete(1.0, tk.END)
        self.clear_plots()
        
        thread = threading.Thread(target=self._analysis_thread, daemon=True)
        thread.start()
    
    def _analysis_thread(self):
        """Background analysis thread"""
        self.start_time = time.time()
        
        try:
            self.log("="*60, 'header')
            self.log(" IDS ANALYSIS STARTED", 'header')
            self.log("="*60, 'header')
            self.log(f"Dataset: {self.evaluator.X_train.shape[0]:,} train, {self.evaluator.X_test.shape[0]:,} test", 'info')
            
            # Step 1: MBGWO
            self.update_progress(5, "Step 1/4: MBGWO Feature Selection...")
            self.log("\n[Step 1] MBGWO Feature Selection", 'header')
            
            n_wolves = self.wolves_var.get()
            n_iter = self.iter_var.get()
            self.log(f"Parameters: {n_wolves} wolves, {n_iter} iterations", 'info')
            
            def mbgwo_callback(iter_num, max_iter, fitness, acc, n_feats):
                if not self.running:
                    return
                prog = 5 + (iter_num / max_iter) * 25
                self.update_progress(prog, f"MBGWO: Iter {iter_num}/{max_iter} | Features: {n_feats} | Acc: {acc:.3f}")
                self.update_timer()
            
            n_selected = self.evaluator.run_mbgwo(
                n_wolves=n_wolves,
                max_iter=n_iter,
                progress_callback=mbgwo_callback
            )
            
            if not self.running:
                return
            
            orig = self.evaluator.X_train.shape[1]
            reduction = (1 - n_selected/orig) * 100
            
            self.log(f" Selected {n_selected}/{orig} features ({reduction:.1f}% reduction)", 'success')
            self.log(f" MBGWO Time: {self.evaluator.timings['mbgwo']:.1f}s", 'time')
            
            # Plot 1: Convergence
            self.plot_convergence()
            
            # Step 2: SVM
            self.update_progress(35, "Step 2/4: Training SVM...")
            self.log("\n[Step 2] SVM Classification", 'header')
            
            # Step 3: RF (train both together)
            svm_res, rf_res = self.evaluator.train_models(
                max_svm_samples=self.svm_var.get()
            )
            
            if not self.running:
                return
            
            self.log(f"  SVM Results:", 'metric')
            for m in ['accuracy', 'precision', 'recall', 'f1_score']:
                self.log(f"    {m:12s}: {svm_res[m]:.4f}", 'metric')
            self.log(f"   SVM Time: {svm_res['train_time']:.1f}s", 'time')
            
            self.update_progress(65, "Step 3/4: Training Random Forest...")
            self.log("\n[Step 3] Random Forest Classification", 'header')
            
            self.log(f"  RF Results:", 'metric')
            for m in ['accuracy', 'precision', 'recall', 'f1_score']:
                self.log(f"    {m:12s}: {rf_res[m]:.4f}", 'metric')
            self.log(f"   RF Time: {rf_res['train_time']:.1f}s", 'time')
            
            # Plot 2: Performance Comparison
            self.plot_performance_comparison()
            
            # Plot 3: Confusion Matrices
            self.plot_confusion_matrices()
            
            # Step 4: Comparison
            self.update_progress(85, "Step 4/4: Generating comparison...")
            self.log("\n" + "="*60, 'header')
            self.log(" MODEL COMPARISON", 'header')
            self.log("="*60, 'header')
            
            comp = self.evaluator.comparison
            self.log(f"\n{'Metric':<15} {'SVM':>10} {'Random Forest':>15} {'Winner':>10}", 'header')
            self.log("-"*55)
            
            for m in ['accuracy', 'precision', 'recall', 'f1_score']:
                sv = comp[m]['svm']
                rv = comp[m]['rf']
                w = comp[m]['winner']
                self.log(f"{m:<15} {sv:>10.4f} {rv:>15.4f} {w:>10}")
            
            self.log(f"\n Overall Winner: {comp['overall']}", 'success')
            
            # Additional plots
            self.plot_feature_reduction()
            
            if 'feature_importance' in rf_res:
                self.plot_feature_importance(rf_res['feature_importance'])
            
            self.plot_timing_breakdown()
            
            # Complete
            total = time.time() - self.start_time
            self.update_progress(100, f"Complete in {timedelta(seconds=int(total))}")
            
            self.log(f"\n⏱ TOTAL TIME: {timedelta(seconds=int(total))}", 'time')
            self.log("\n ANALYSIS COMPLETE! ", 'success')
            self.lbl_status.config(text=f" Complete in {timedelta(seconds=int(total))}")
            
            # Enable save button
            self.btn_save.config(state=tk.NORMAL)
            
        except Exception as e:
            self.log(f"\n❌ ERROR: {str(e)}", 'error')
            import traceback
            self.log(traceback.format_exc(), 'error')
            self.lbl_status.config(text=" Error")
        
        finally:
            self.running = False
            self.btn_run.config(state=tk.NORMAL)
            self.btn_stop.config(state=tk.DISABLED)
            self.btn_load.config(state=tk.NORMAL)
            self.update_timer()
    
    def clear_plots(self):
        """Clear all plot tabs"""
        for tab_name, frame in self.plot_tabs.items():
            for widget in frame.winfo_children():
                widget.destroy()
    
    def embed_plot_in_tab(self, tab_name, fig):
        """Embed a matplotlib figure in a tab"""
        frame = self.plot_tabs.get(tab_name)
        if frame is None:
            return
        
        # Clear existing content
        for widget in frame.winfo_children():
            widget.destroy()
        
        # Embed figure
        canvas = FigureCanvasTkAgg(fig, master=frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # Add toolbar
        toolbar = NavigationToolbar2Tk(canvas, frame)
        toolbar.update()
        toolbar.pack(side=tk.BOTTOM, fill=tk.X)
        
        self.plots[tab_name] = fig
    
    def plot_convergence(self):
        """Plot MBGWO convergence curve"""
        if not self.evaluator.mbgwo:
            return
        
        fig = Figure(figsize=(8, 4), dpi=100, facecolor='#0d1117')
        ax = fig.add_subplot(111)
        ax.set_facecolor('#0d1117')
        
        curve = self.evaluator.mbgwo.convergence_curve
        if curve:
            ax.plot(range(1, len(curve)+1), curve, 'b-', linewidth=2.5, 
                   marker='o', markersize=4, color='#58a6ff')
            ax.axhline(y=max(curve), color='#f85149', linestyle='--', alpha=0.7,
                      label=f'Best: {max(curve):.4f}')
            
            ax.set_xlabel('Iteration', color='#c9d1d9', fontsize=11)
            ax.set_ylabel('Fitness Score', color='#c9d1d9', fontsize=11)
            ax.set_title('MBGWO Convergence Curve', color='#58a6ff', fontsize=13, fontweight='bold')
            ax.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9')
            ax.grid(True, alpha=0.2, color='#30363d')
            ax.tick_params(colors='#8b949e')
            
            for spine in ax.spines.values():
                spine.set_color('#30363d')
            
            fig.tight_layout()
            self.embed_plot_in_tab('Convergence', fig)
    
    def plot_performance_comparison(self):
        """Plot SVM vs RF comparison"""
        fig = Figure(figsize=(8, 5), dpi=100, facecolor='#0d1117')
        
        # Bar chart
        ax1 = fig.add_subplot(121)
        ax1.set_facecolor('#0d1117')
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        svm_vals = [self.evaluator.svm_results[m] for m in ['accuracy', 'precision', 'recall', 'f1_score']]
        rf_vals = [self.evaluator.rf_results[m] for m in ['accuracy', 'precision', 'recall', 'f1_score']]
        
        x = np.arange(len(metrics))
        width = 0.35
        
        ax1.bar(x - width/2, svm_vals, width, label='SVM', color='#58a6ff', alpha=0.9)
        ax1.bar(x + width/2, rf_vals, width, label='Random Forest', color='#3fb950', alpha=0.9)
        
        ax1.set_ylabel('Score', color='#c9d1d9', fontsize=11)
        ax1.set_title('Performance Metrics', color='#58a6ff', fontsize=12, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(metrics, color='#c9d1d9')
        ax1.set_ylim(0, 1.15)
        ax1.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9')
        ax1.grid(axis='y', alpha=0.2, color='#30363d')
        ax1.tick_params(colors='#8b949e')
        
        for spine in ax1.spines.values():
            spine.set_color('#30363d')
        
        # Radar chart
        ax2 = fig.add_subplot(122, projection='polar')
        ax2.set_facecolor('#0d1117')
        
        angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
        svm_v = svm_vals + [svm_vals[0]]
        rf_v = rf_vals + [rf_vals[0]]
        angles += angles[:1]
        
        ax2.plot(angles, svm_v, 'o-', linewidth=2, label='SVM', color='#58a6ff')
        ax2.fill(angles, svm_v, alpha=0.15, color='#58a6ff')
        ax2.plot(angles, rf_v, 'o-', linewidth=2, label='RF', color='#3fb950')
        ax2.fill(angles, rf_v, alpha=0.15, color='#3fb950')
        
        ax2.set_xticks(angles[:-1])
        ax2.set_xticklabels(metrics, color='#c9d1d9')
        ax2.set_title('Radar Comparison', color='#58a6ff', fontsize=12, fontweight='bold', pad=20)
        ax2.legend(facecolor='#161b22', edgecolor='#30363d', labelcolor='#c9d1d9',
                  loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax2.set_ylim(0, 1.0)
        ax2.tick_params(colors='#8b949e')
        
        fig.tight_layout()
        self.embed_plot_in_tab('Performance', fig)
    
    def plot_confusion_matrices(self):
        """Plot confusion matrices"""
        fig = Figure(figsize=(8, 4), dpi=100, facecolor='#0d1117')
        
        class_names = self.evaluator.preprocessor.target_encoder.classes_
        
        # SVM
        ax1 = fig.add_subplot(121)
        cm_svm = self.evaluator.svm_results['cm']
        sns.heatmap(cm_svm, annot=True, fmt='d', cmap='Blues', ax=ax1,
                   xticklabels=class_names, yticklabels=class_names,
                   cbar=False)
        ax1.set_title(f'SVM (Acc: {self.evaluator.svm_results["accuracy"]:.3f})',
                     color='#58a6ff', fontsize=11, fontweight='bold')
        ax1.set_xlabel('Predicted', color='#c9d1d9')
        ax1.set_ylabel('Actual', color='#c9d1d9')
        ax1.tick_params(colors='#8b949e')
        
        # RF
        ax2 = fig.add_subplot(122)
        cm_rf = self.evaluator.rf_results['cm']
        sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens', ax=ax2,
                   xticklabels=class_names, yticklabels=class_names,
                   cbar=False)
        ax2.set_title(f'Random Forest (Acc: {self.evaluator.rf_results["accuracy"]:.3f})',
                     color='#58a6ff', fontsize=11, fontweight='bold')
        ax2.set_xlabel('Predicted', color='#c9d1d9')
        ax2.set_ylabel('Actual', color='#c9d1d9')
        ax2.tick_params(colors='#8b949e')
        
        fig.tight_layout()
        self.embed_plot_in_tab('Confusion Matrix', fig)
    
    def plot_feature_importance(self, importances):
        """Plot feature importance"""
        fig = Figure(figsize=(8, 5), dpi=100, facecolor='#0d1117')
        ax = fig.add_subplot(111)
        ax.set_facecolor('#0d1117')
        
        n_show = min(15, len(importances))
        indices = np.argsort(importances)[-n_show:]
        feature_names = self.evaluator.preprocessor.feature_names
        
        # Get names for selected features
        sel_indices = self.evaluator.mbgwo.selected_features_indices
        names = [feature_names[i] if i < len(feature_names) else f'F{i}' 
                for i in sel_indices[indices]]
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, n_show))
        ax.barh(range(n_show), importances[indices], color=colors)
        ax.set_yticks(range(n_show))
        ax.set_yticklabels(names, color='#c9d1d9')
        ax.set_xlabel('Importance', color='#c9d1d9', fontsize=11)
        ax.set_title('Top Feature Importance (Random Forest)', color='#58a6ff', fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.2, color='#30363d')
        ax.tick_params(colors='#8b949e')
        
        for spine in ax.spines.values():
            spine.set_color('#30363d')
        
        fig.tight_layout()
        self.embed_plot_in_tab('Feature Importance', fig)
    
    def plot_feature_reduction(self):
        """Plot feature reduction"""
        fig = Figure(figsize=(8, 4), dpi=100, facecolor='#0d1117')
        
        original = self.evaluator.X_train.shape[1]
        selected = len(self.evaluator.mbgwo.selected_features_indices)
        removed = original - selected
        
        # Pie chart
        ax1 = fig.add_subplot(121)
        sizes = [selected, removed]
        labels = [f'Selected\n({selected})', f'Removed\n({removed})']
        colors = ['#3fb950', '#f85149']
        
        ax1.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
               startangle=90, textprops={'color': '#c9d1d9', 'fontsize': 10})
        ax1.set_title('Feature Reduction', color='#58a6ff', fontsize=12, fontweight='bold')
        
        # Bar
        ax2 = fig.add_subplot(122)
        ax2.set_facecolor('#0d1117')
        ax2.bar(['Before MBGWO', 'After MBGWO'], [original, selected],
               color=['#58a6ff', '#3fb950'], width=0.5)
        ax2.set_ylabel('Features', color='#c9d1d9', fontsize=11)
        ax2.set_title('Feature Count', color='#58a6ff', fontsize=12, fontweight='bold')
        ax2.grid(axis='y', alpha=0.2, color='#30363d')
        ax2.tick_params(colors='#8b949e')
        
        for i, v in enumerate([original, selected]):
            ax2.text(i, v + 1, str(v), ha='center', color='#c9d1d9', fontweight='bold')
        
        for spine in ax2.spines.values():
            spine.set_color('#30363d')
        
        fig.tight_layout()
        self.embed_plot_in_tab('Feature Reduction', fig)
    
    def plot_timing_breakdown(self):
        """Plot timing breakdown"""
        fig = Figure(figsize=(8, 4), dpi=100, facecolor='#0d1117')
        ax = fig.add_subplot(111)
        ax.set_facecolor('#0d1117')
        
        timings = self.evaluator.timings
        # Add model training times
        timings['SVM Train'] = self.evaluator.svm_results.get('train_time', 0)
        timings['RF Train'] = self.evaluator.rf_results.get('train_time', 0)
        
        labels = list(timings.keys())
        values = list(timings.values())
        colors_palette = ['#58a6ff', '#3fb950', '#d2991d', '#f85149', '#bc8cff', '#79c0ff']
        
        ax.bar(labels, values, color=colors_palette[:len(labels)], edgecolor='#30363d')
        ax.set_ylabel('Time (seconds)', color='#c9d1d9', fontsize=11)
        ax.set_title('Processing Time Breakdown', color='#58a6ff', fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.2, color='#30363d')
        ax.tick_params(colors='#8b949e')
        
        for i, v in enumerate(values):
            ax.text(i, v + 0.3, f'{v:.1f}s', ha='center', color='#c9d1d9', fontweight='bold')
        
        for spine in ax.spines.values():
            spine.set_color('#30363d')
        
        fig.tight_layout()
        self.embed_plot_in_tab('Timing', fig)
    
    def save_results(self):
        """Save all results"""
        output_dir = filedialog.askdirectory(title="Select Output Directory")
        if not output_dir:
            return
        
        try:
            # Save plots
            for name, fig in self.plots.items():
                fig.savefig(f'{output_dir}/{name.replace(" ", "_").lower()}.png', 
                           dpi=300, bbox_inches='tight', facecolor='#0d1117')
            
            # Save report
            report = self.results_text.get(1.0, tk.END)
            with open(f'{output_dir}/analysis_report.txt', 'w') as f:
                f.write(report)
            
            self.log(f"✅ Results saved to: {output_dir}", 'success')
            messagebox.showinfo("Success", f"Results saved to:\n{output_dir}")
            
        except Exception as e:
            self.log(f" Error saving: {e}", 'error')
    
    def on_closing(self):
        """Handle window close"""
        self.running = False
        self.root.destroy()


# ============================================================
# MAIN
# ============================================================

def main():
    """Main entry point"""
    
    print("""
    ╔═══════════════════════════════════════════════════╗
    ║       IDS with MBGWO - Cybersecurity Assignment   ║
    ║   ITC411 - Complex Computing Problem              ║
    ║                                                   ║
    ║   Requirements Satisfied:                         ║
    ║   ✓ Data Cleaning & Preprocessing                ║
    ║   ✓ MBGWO Feature Selection                      ║
    ║   ✓ SVM Classification                          ║
    ║   ✓ Random Forest Comparison                    ║
    ║   ✓ All Metrics (Acc, Prec, Rec, F1)            ║
    ║   ✓ GUI with Real-time Plots                    ║
    ║   ✓ Professional Visualizations                 ║
    ║   ✓ Report Generation                           ║
    ╚═══════════════════════════════════════════════════╝
    """)
    
    root = tk.Tk()
    app = IDSApplication(root)
    
    # Center window
    root.update_idletasks()
    w = root.winfo_width()
    h = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (w // 2)
    y = (root.winfo_screenheight() // 2) - (h // 2)
    root.geometry(f'{w}x{h}+{x}+{y}')
    
    root.mainloop()


if __name__ == "__main__":
    main()