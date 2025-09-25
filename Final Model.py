
import re
import json
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import pandas as pd
try:
    from docx import Document
except Exception as e:
    raise ImportError from e
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, recall_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib
import numpy as np
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
try:
    import torch
    from transformers import AutoTokenizer, AutoModel
    _TRANSFORMERS_OK = True
except Exception:
    _TRANSFORMERS_OK = False


# ============================================================================= CONFIG
SAMPLES_FILE = 'samples.json'
CORRECTIONS_FILE = 'corrections.json'
MODEL_FILE = 'learner_fast.pkl'
DEBUG_LOG = 'debug_log.txt'


# ============================================================================= NORMALIZATION 
# Persian & Arabic digits + thin spaces 
PERSIAN_DIGIT_MAP = str.maketrans({
    '۰':'0','۱':'1','۲':'2','۳':'3','۴':'4','۵':'5','۶':'6','۷':'7','۸':'8','۹':'9',
    '٠':'0','١':'1','٢':'2','٣':'3','٤':'4','٥':'5','٦':'6','٧':'7','٨':'8','٩':'9',
    '\u200c':' ','\xa0':' '
})

def log_debug(msg: str):
    try:
        t = time.strftime('%Y-%m-%d %H:%M:%S')
        with open(DEBUG_LOG, 'a', encoding='utf-8') as f:
            f.write(f'[{t}] {msg}\n')
    except Exception:
        pass
    print(msg)

def normalize_letters(s: str) -> str:
    return s.replace('ي','ی').replace('ك','ک') if s else ''

def normalize_text(s) -> str:
    if s is None:
        return ''
    s = str(s)
    s = normalize_letters(s)
    s = s.translate(PERSIAN_DIGIT_MAP)
    # remove bidi marks / tabs, collapse spaces
    s = re.sub(r'[\u200f\u200e\u202a-\u202e]', '', s)
    s = re.sub(r'[\t\r\f]+', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


# ============================================================================= PERSISTENT CORRECTIONS
class CorrectionsStore:
    def __init__(self, filename=CORRECTIONS_FILE):
        self.filepath = Path(filename)
        if self.filepath.exists():
            try:
                with open(self.filepath,'r',encoding='utf-8') as f:
                    self.corrections = json.load(f)
            except Exception:
                self.corrections = {}
        else:
            self.corrections = {}

    def _key(self, col, old):
        if old is None:
            old = ''
        return f"{col}|||{old}"

    def add(self, col, old, new, filename=None):
        key = self._key(col, old)
        self.corrections[key] = {'new': new, 'file': filename}
        self.save()

    def get(self, col, old):
        key = self._key(col, old)
        v = self.corrections.get(key)
        return v['new'] if v else None

    def save(self):
        try:
            with open(self.filepath,'w',encoding='utf-8') as f:
                json.dump(self.corrections, f, ensure_ascii=False, indent=2)
        except Exception as e:
            log_debug(f"Failed to save corrections: {e}")


# ============================================================================= DOCX EXTRACTION

# Keywords 
KW_IRR = ['irr','نرخ بازده','بازده داخلی','نرخ بازده داخلی','internal rate']
KW_NPV = ['npv','خالص ارزش فعلی','ارزش فعلی خالص','net present']
KW_DR  = ['نرخ تنزیل','discount rate','تنزیل']
KW_PB  = ['دوره بازگشت','payback']
KW_PROP= ['تسهیلات پیشنهادی','تسهیلات','proposed facilities','facility','وام','تسهيلات']
KW_IND = ['صنعت','حوزه فعالیت','حوزه','industry','فعالیت']

_UNITS = [
    'میلیون ریال','میلیارد ریال','هزار میلیارد ریال','ریال',
    'میلیون تومان','میلیارد تومان','تومان',
    'میلیون دلار','میلیارد دلار','دلار','usd','$',
    'میلیون یورو','میلیارد یورو','یورو','eur','€',
    'میلیون یوان','میلیارد یوان','یوان','یوآن','yuan','cny','¥',
]

def _norm_letters(s: str) -> str:
    return (s or '').replace('ي','ی').replace('ك','ک').replace('\u200c',' ').strip()

def _for_match(s: str) -> str:
    return _norm_letters(s).lower()

def _contains_any(text: str, keys) -> bool:
    t = _for_match(text)
    return any(k in t for k in keys)

def _has_number(text: str) -> bool:
    if not text:
        return False
    t = _norm_letters(text).translate(PERSIAN_DIGIT_MAP)
    return bool(re.search(r'\d', t))

def _has_unit(text: str) -> bool:
    if not text:
        return False
    mt = _for_match(text)
    return any(u in mt for u in _UNITS)

# Row wise helper
def _first_nonempty_after(row_raw, j_key):

    C = len(row_raw)
    order = []
    if j_key + 1 < C: order.append(j_key + 1)
    if j_key - 1 >= 0: order.append(j_key - 1)
    seen = set(order)
    for jj in range(C):
        if jj not in seen:
            order.append(jj)
    for jj in order:
        val = (row_raw[jj] or '').strip()
        if val:
            return jj, val
    return None, None

def _concat_if_split(row_raw, idx_number):

    C = len(row_raw)
    for k in (idx_number + 1, idx_number - 1):
        if 0 <= k < C and _has_unit(row_raw[k]):
            left = (row_raw[idx_number] or '').strip()
            right = (row_raw[k] or '').strip()
            if left and right:
                return f"{left} {right}"
    return (row_raw[idx_number] or '').strip()

def _pick_propfacilities(row_raw, j_key, key_cell_text: str):
 
    C = len(row_raw)
    neighbor_idxs = []
    if j_key + 1 < C: neighbor_idxs.append(j_key + 1)
    if j_key - 1 >= 0: neighbor_idxs.append(j_key - 1)

    # 1) Neighbor with both number and unit
    for jj in neighbor_idxs:
        txt = (row_raw[jj] or '').strip()
        if txt and _has_number(txt) and _has_unit(txt):
            return txt

    # 2) Neighbor with number only → attach unit if found
    for jj in neighbor_idxs:
        txt = (row_raw[jj] or '').strip()
        if txt and _has_number(txt) and not _has_unit(txt):
            combined = _concat_if_split(row_raw, jj)
            if combined and _has_unit(combined):
                return combined
            # Use unit embedded in key cell text if present
            if _has_unit(key_cell_text):
                unit = (key_cell_text or '').strip()
                return f"{txt} {unit}"
            return txt

    # 3) Neighbor with unit only → look for a number in the other neighbor or row
    for jj in neighbor_idxs:
        txt = (row_raw[jj] or '').strip()
        if txt and _has_unit(txt) and not _has_number(txt):
            other = (j_key + 1) if jj == (j_key - 1) else (j_key - 1)
            if 0 <= other < C and _has_number(row_raw[other]):
                num = (row_raw[other] or '').strip()
                return f"{num} {txt}"
            for kk in range(C):
                if kk != jj and _has_number(row_raw[kk]):
                    return f"{(row_raw[kk] or '').strip()} {txt}"
            return txt

    # 4) Scan entire row for any useful token (number/unit) and merge if needed
    for jj in range(C):
        txt = (row_raw[jj] or '').strip()
        if txt and (_has_number(txt) or _has_unit(txt)):
            if _has_number(txt) and not _has_unit(txt):
                combined = _concat_if_split(row_raw, jj)
                if combined and _has_unit(combined):
                    return combined
                if _has_unit(key_cell_text):
                    return f"{txt} {(key_cell_text or '').strip()}"
            return txt

    # 5) Fallback to first non-empty cell
    for jj in range(C):
        txt = (row_raw[jj] or '').strip()
        if txt:
            return txt
    return None

# Table scoring and selection 
TABLE_HINTS = ['شاخص','شاخص‌های مالی','financial','kpi','npv','irr','discount','payback','تسهیلات پیشنهادی','صنعت']

def _score_table(table) -> int:

    score = 0
    for row in table.rows:
        for c in row.cells:
            t = _for_match((c.text or ''))
            if any(k in t for k in KW_IRR+KW_NPV+KW_DR+KW_PB+KW_PROP+KW_IND):
                score += 3
            if any(h in t for h in TABLE_HINTS):
                score += 1
    return score

def _choose_kpi_table(doc):
    
    best, best_score = None, -1
    for t in getattr(doc, 'tables', []):
        s = _score_table(t)
        if s > best_score:
            best, best_score = t, s
    return best

# Extraction from the selected table
def _extract_from_selected_table(table) -> dict:
  
    out = {'IRR': None,'NPV': None,'DiscountRate': None,'PaybackPeriod': None,'ProposedFacilities': None,'Industry': None}
    rows_raw   = [[(cell.text or '').strip() for cell in row.cells] for row in table.rows]
    rows_match = [[_for_match(c) for c in row] for row in rows_raw]
    for row_raw, row_match in zip(rows_raw, rows_match):
        for j, cell_m in enumerate(row_match):
            # Key → neighbor
            if out['IRR'] is None and ('irr' in cell_m or _contains_any(cell_m, [k for k in KW_IRR if k!='irr'])):
                _, v = _first_nonempty_after(row_raw, j); out['IRR'] = v
            if out['NPV'] is None and ('npv' in cell_m or _contains_any(cell_m, [k for k in KW_NPV if k!='npv'])):
                _, v = _first_nonempty_after(row_raw, j); out['NPV'] = v
            if out['DiscountRate'] is None and _contains_any(cell_m, KW_DR):
                _, v = _first_nonempty_after(row_raw, j); out['DiscountRate'] = v
            if out['PaybackPeriod'] is None and _contains_any(cell_m, KW_PB):
                _, v = _first_nonempty_after(row_raw, j); out['PaybackPeriod'] = v
            if out['ProposedFacilities'] is None and _contains_any(cell_m, KW_PROP):
                out['ProposedFacilities'] = _pick_propfacilities(row_raw, j, key_cell_text=row_raw[j])
            if out['Industry'] is None and _contains_any(cell_m, KW_IND):
                _, v = _first_nonempty_after(row_raw, j); out['Industry'] = v
    return out

# Paragraph-level fallback
def _extract_from_paragraphs(doc) -> dict:

    out = {}
    lines_raw   = [(p.text or '').strip() for p in doc.paragraphs if (p.text or '').strip()]
    lines_match = [_for_match(x) for x in lines_raw]
    blob_match  = ' '.join(lines_match)

    def pick_raw_for(keys):
        for raw, m in zip(lines_raw, lines_match):
            if any(k in m for k in keys):
                return raw
        return None

    if 'irr' in blob_match or any(k in blob_match for k in KW_IRR): out['IRR'] = pick_raw_for(KW_IRR)
    if 'npv' in blob_match or any(k in blob_match for k in KW_NPV): out['NPV'] = pick_raw_for(KW_NPV)
    if any(k in blob_match for k in KW_DR): out['DiscountRate'] = pick_raw_for(KW_DR)
    if any(k in blob_match for k in KW_PB): out['PaybackPeriod'] = pick_raw_for(KW_PB)
    if any(k in blob_match for k in KW_PROP): out['ProposedFacilities'] = pick_raw_for(KW_PROP)
    if any(k in blob_match for k in KW_IND): out['Industry'] = pick_raw_for(KW_IND)
    return out

# Public extraction API 
def extract_from_docx(path: Path) -> dict:

    result = {'IRR': None,'NPV': None,'DiscountRate': None,'PaybackPeriod': None,'ProposedFacilities': None,'Industry': None}
    try:
        doc = Document(str(path))
    except Exception as e:
        log_debug(f"Document read failed {path}: {e}")
        return result

    try:
        best = _choose_kpi_table(doc)
        if best is not None:
            out = _extract_from_selected_table(best)
            result.update({k: v for k, v in out.items() if v})
        # Paragraph fallback if anything is still missing
        if any(v is None for v in result.values()):
            outp = _extract_from_paragraphs(doc)
            for k, v in outp.items():
                if result.get(k) is None and v is not None:
                    result[k] = v
    except Exception as e:
        log_debug(f"Extraction error in {path}: {e}")

    for k in list(result.keys()):
        if isinstance(result[k], str) and not result[k].strip():
            result[k] = None
    return result


# ============================================================================= LEARNER (BERT)
SAMPLES_FILE = 'samples.json'
MODEL_FILE   = 'learner_fast.pkl'
DEFAULT_BERT_MODEL = 'HooshvareLab/bert-fa-zwnj-base'   # Persian baseline
FALLBACK_BERT_MODEL = 'bert-base-multilingual-cased'    # Safe fallback

class BertLearner:

    def __init__(self,
                 samples_file: str = SAMPLES_FILE,
                 model_file: str = MODEL_FILE,
                 bert_model_name: str = DEFAULT_BERT_MODEL):
        # Paths
        self.samples_path = Path(samples_file)
        self.model_path   = Path(model_file)

        # Data & model holders
        self.samples = self._load_samples()
        self.label_enc = None
        self.clf = LogisticRegression(max_iter=2000)

        # BERT backbone (frozen)
        self.bert_model_name = bert_model_name
        self.tok, self.bert, self.device = self._load_bert(bert_model_name)

        # If a trained artifact exists, load it
        self._maybe_load_trained()

    # Public API

    def add_sample(self, old_text: str, new_label: str, file_name: str = '', col_name: str = ''):
        
        self.samples.append({
            'old': normalize_text(old_text),
            'new': str(new_label),
            'file': str(file_name),
            'col':  str(col_name),
        })
        self._save_samples()

    def can_train(self) -> bool:
        y = [s['new'] for s in self.samples if s.get('new', '').strip() != '']
        return len(set(y)) >= 2 and len(y) >= 3

    def train(self):
        t0 = time.time()

        labeled = [s for s in self.samples if s.get('new', '').strip() != '']
        if len(labeled) == 0:
            return False, "No labeled samples."
        if len(set(s['new'] for s in labeled)) < 2:
            return False, "Need at least 2 classes."

        # Prepare texts and labels
        X_texts = [self._compose_text(s) for s in labeled]
        y = [s['new'] for s in labeled]

        # Encode labels
        self.label_enc = LabelEncoder()
        y_enc = self.label_enc.fit_transform(y)

        # Embed with BERT (one pass)
        X = self._embed_with_bert(X_texts)

        # Train/test split (cap test size at 4, min 1); stratify when safe
        test_size = min(max(1, round(0.1 * len(y_enc))), 4)
        stratify = y_enc if self._can_stratify(y_enc, test_size) else None

        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y_enc,
            test_size=test_size,
            random_state=42,
            stratify=stratify
        )

        # Fit linear head
        self.clf = LogisticRegression(max_iter=2000)
        self.clf.fit(X_tr, y_tr)

        # Evaluate
        y_pred = self.clf.predict(X_te)
        y_true_lbl = self.label_enc.inverse_transform(y_te)
        y_pred_lbl = self.label_enc.inverse_transform(y_pred)

        metrics = {
            'accuracy': float(accuracy_score(y_true_lbl, y_pred_lbl)),
            'recall':   float(recall_score(y_true_lbl, y_pred_lbl, average='macro', zero_division=0)),
            'f1':       float(f1_score(y_true_lbl, y_pred_lbl, average='macro', zero_division=0)),
            'n_train':  int(len(y_tr)),
            'n_test':   int(len(y_te)),
            'classes':  [str(c) for c in self.label_enc.classes_],
            'duration_s': round(time.time() - t0, 2),
        }

        # Persist artifacts
        self._save_model()
        return True, metrics

    def predict(self, old_text: str, col_name: str = '', file_name: str = ''):
        
        if self.label_enc is None or self.clf is None:
            return None
        x = self._embed_with_bert([self._compose_text({
            'old': old_text, 'col': col_name, 'file': file_name
        })])
        y_enc = self.clf.predict(x)
        return self.label_enc.inverse_transform(y_enc)[0]

    # Private helpers

    def _compose_text(self, s: dict) -> str:
        
        col = s.get('col', '')
        old = normalize_text(s.get('old', ''))
        fil = s.get('file', '')
        return f"{col} ||| {old} ||| file:{fil}"

    def _load_samples(self):
        
        if self.samples_path.exists():
            try:
                return json.load(open(self.samples_path, 'r', encoding='utf-8'))
            except Exception:
                return []
        return []

    def _save_samples(self):
       
        try:
            json.dump(self.samples, open(self.samples_path, 'w', encoding='utf-8'),
                      ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _save_model(self):
       
        try:
            joblib.dump({
                'clf': self.clf,
                'label_enc': self.label_enc,
                'bert_model_name': self.bert_model_name
            }, str(self.model_path))
        except Exception:
            pass

    def _maybe_load_trained(self):
        
        if not self.model_path.exists():
            return
        try:
            data = joblib.load(str(self.model_path))
            self.clf = data.get('clf', self.clf)
            self.label_enc = data.get('label_enc', None)
            self.bert_model_name = data.get('bert_model_name', self.bert_model_name)
        except Exception:
            pass

    def _load_bert(self, name: str):
       
        try:
            tok = AutoTokenizer.from_pretrained(name)
            mdl = AutoModel.from_pretrained(name)
        except Exception:
            tok = AutoTokenizer.from_pretrained(FALLBACK_BERT_MODEL)
            mdl = AutoModel.from_pretrained(FALLBACK_BERT_MODEL)

        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        mdl.eval().to(device)
        return tok, mdl, device

    def _embed_with_bert(self, texts, max_length=256, batch_size=16):
      
        all_embs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                chunk = texts[i:i+batch_size]
                tk = self.tok(
                    chunk,
                    padding=True, truncation=True,
                    max_length=max_length,
                    return_tensors='pt'
                ).to(self.device)
                out = self.bert(**tk)
                emb = out.last_hidden_state.mean(dim=1).cpu().numpy()
                all_embs.append(emb)
        return np.vstack(all_embs) if all_embs else np.zeros((0, 768), dtype=np.float32)

    def _can_stratify(self, y_enc, test_size):
        
        classes, counts = np.unique(y_enc, return_counts=True)
        return (counts.min() >= 2) and (test_size >= len(classes))


# ============================================================================= GUI APP
class ExtractorApp:
    def __init__(self, root):
        self.root = root
        root.title("Data Extractor")
        
        self.df = pd.DataFrame()
        self.corrections = CorrectionsStore()
        self.learner = BertLearner()
        
        self.training = False
        self.train_lock = threading.Lock()   # prevents double training

        # --- Top bar ---
        top = ttk.Frame(root, padding=6)
        top.pack(fill='x')
        ttk.Button(top, text="Select .docx files", command=self.select_files).pack(side='left', padx=4)

        self.train_btn = ttk.Button(top, text="Train Model", command=self.on_train_clicked)
        self.train_btn.pack(side='left', padx=4)

        ttk.Button(top, text="Show Metrics", command=self.show_metrics_window).pack(side='left', padx=4)
        ttk.Button(top, text="Export to Excel", command=self.export_excel).pack(side='left', padx=4)
        ttk.Button(top, text="Exit", command=root.quit).pack(side='right', padx=4)

        # --- Table ---
        cols = ['file','IRR','NPV','DiscountRate','PaybackPeriod','ProposedFacilities','Industry']
        self.cols = cols
        frame = ttk.Frame(root)
        frame.pack(fill='both', expand=True)
        self.tree = ttk.Treeview(frame, columns=cols, show='headings')
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=180, anchor='w')
        vsb = ttk.Scrollbar(frame, orient='vertical', command=self.tree.yview)
        hsb = ttk.Scrollbar(frame, orient='horizontal', command=self.tree.xview)
        self.tree.configure(yscroll=vsb.set, xscroll=hsb.set)
        self.tree.grid(row=0, column=0, sticky='nsew')
        vsb.grid(row=0, column=1, sticky='ns')
        hsb.grid(row=1, column=0, sticky='ew')
        frame.rowconfigure(0, weight=1); frame.columnconfigure(0, weight=1)
        self.tree.bind("<Double-1>", self.on_double_click)

        # Status/metrics
        self.metrics = {'accuracy': None, 'recall': None, 'f1': None}
        self.status = tk.StringVar(value="No files loaded.")
        ttk.Label(root, textvariable=self.status, anchor='w').pack(fill='x', padx=6, pady=4)

    # File selection & extraction
    def select_files(self):
        fps = filedialog.askopenfilenames(title="Select .docx files", filetypes=[("Word files","*.docx")])
        if not fps: 
            return
        rows = []
        for fp in fps:
            p = Path(fp)
            extracted = extract_from_docx(p)
            rows.append({
                'file': p.name,
                'IRR': extracted.get('IRR'),
                'NPV': extracted.get('NPV'),
                'DiscountRate': extracted.get('DiscountRate'),
                'PaybackPeriod': extracted.get('PaybackPeriod'),
                'ProposedFacilities': extracted.get('ProposedFacilities'),
                'Industry': extracted.get('Industry')
            })
            log_debug(f"Extracted from {p.name}: {extracted}")
        self.df = pd.DataFrame(rows)
        self.refresh_tree()
        self.status.set(f"Loaded {len(self.df)} files.")
        self.compute_metrics()

    def refresh_tree(self):
        for r in self.tree.get_children(): 
            self.tree.delete(r)
        for i, row in self.df.iterrows():
            vals = [row.get(c) if pd.notna(row.get(c)) else '' for c in self.cols]
            self.tree.insert('', 'end', iid=str(i), values=vals)

    # Inline edit with double click
    def on_double_click(self, event):
        region = self.tree.identify("region", event.x, event.y)
        if region != "cell": 
            return
        rowid = self.tree.identify_row(event.y)
        col = self.tree.identify_column(event.x)
        col_idx = int(col.replace('#','')) - 1
        col_name = self.cols[col_idx]
        cur_val = self.tree.set(rowid, col_name)
        ed = tk.Toplevel(self.root)
        ed.title(f"Edit {col_name}")
        ttk.Label(ed, text=f"File: {self.df.at[int(rowid),'file']}").pack(anchor='w', padx=8, pady=4)
        txt = tk.Text(ed, width=110, height=6); txt.pack(padx=8, pady=8)
        txt.insert('1.0', cur_val)

        def save_edit():
            new = txt.get('1.0','end').strip()
            idx = int(rowid)
            old_val = self.df.at[idx, col_name]
            self.df.at[idx, col_name] = new if new else None
            filename = self.df.at[idx, 'file']
            # persist correction + add training sample
            self.corrections.add(col_name, old_val, new, filename=filename)
            self.learner.add_sample(old_val if old_val is not None else '', new if new is not None else '', filename=filename, col=col_name)
            self.refresh_tree()
            self.status.set(f"Edited {filename} - {col_name}")
            ed.destroy()

        ttk.Button(ed,text="Save",command=save_edit).pack(side='left', padx=8, pady=6)
        ttk.Button(ed,text="Cancel",command=ed.destroy).pack(side='right', padx=8, pady=6)

    # Export
    def export_excel(self):
        if self.df.empty:
            messagebox.showinfo("No data","داده‌ای برای ذخیره وجود ندارد.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel","*.xlsx")])
        if not path: 
            return
        wanted = ['file','IRR','NPV','DiscountRate','PaybackPeriod','ProposedFacilities','Industry']
        out = self.df.copy()
        for c in wanted:
            if c not in out.columns:
                out[c] = ''
        out[wanted].to_excel(path, index=False)
        messagebox.showinfo("Saved", f"Saved to {path}")

    # Metrics
    def compute_metrics(self):
        if not self.learner.samples:
            self.metrics = {'accuracy': None, 'recall': None, 'f1': None}
            return
        y_true, y_pred = [], []
        for s in self.learner.samples:
            new = s.get('new','')
            if new == '':
                continue
            old = s.get('old','')
            col = s.get('col','')
            filename = s.get('file','')
            y_true.append(new)
            pred = None
            if self.learner.is_trained:
                pred = self.learner.predict(old, col=col, filename=filename)
            if pred is None:
                pred = old if old is not None else ''
            y_pred.append(pred if pred is not None else '')
        if not y_true:
            self.metrics = {'accuracy': None, 'recall': None, 'f1': None}
            return
        try:
            acc = accuracy_score(y_true, y_pred)
            rec = recall_score(y_true, y_pred, average='macro', zero_division=0)
            f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        except Exception:
            exact = [1 if a==b else 0 for a,b in zip(y_true, y_pred)]
            acc = sum(exact)/len(exact)
            rec = acc
            f1 = acc
        self.metrics = {'accuracy': acc, 'recall': rec, 'f1': f1}

    # Train
    def on_train_clicked(self):
        if self.training:
            messagebox.showinfo("Training", "Training already in progress. Please wait.")
            return
        if not self.learner.can_train():
            messagebox.showinfo("Training", "Not enough corrected samples to train. Please add more corrections.")
            return
        # lock to prevent re-entrancy
        if not self.train_lock.acquire(blocking=False):
            messagebox.showinfo("Training", "Training already in progress. Please wait.")
            return

        self.train_btn.config(state='disabled')
        self.training = True

        progress_win = tk.Toplevel(self.root)
        progress_win.title("Training Progress")
        progress_label = tk.StringVar(value="Training started...")
        ttk.Label(progress_win, textvariable=progress_label, padding=8).pack()
        progress_bar = ttk.Progressbar(progress_win, mode='indeterminate')
        progress_bar.pack(fill='x', padx=8, pady=8)
        progress_bar.start(10)


        def train_thread():
            t0 = time.time()
            ok, res = self.learner.train()
            duration = time.time() - t0

            def on_done():
                progress_bar.stop()
                progress_win.destroy()
                self.training = False
                self.train_btn.config(state='normal')
                try:
                    self.train_lock.release()
                except RuntimeError:
                    pass

                if not ok:
                    messagebox.showerror("Training", f"Training failed: {res}")
                    log_debug(f"Training failed: {res}")
                    return
                if isinstance(res, dict):
                    self.metrics = {'accuracy': res.get('accuracy'), 'recall': res.get('recall'), 'f1': res.get('f1')}
                else:
                    self.compute_metrics()
                messagebox.showinfo("Training", f"Training completed in {duration:.1f}s.")
                self.show_metrics_window()

            self.root.after(100, on_done)

        threading.Thread(target=train_thread, daemon=True).start()

    # Metrics window
    def show_metrics_window(self):
        self.compute_metrics()
        win = tk.Toplevel(self.root)
        win.title("Model Metrics")
        fig, ax = plt.subplots(figsize=(5,3))
        canvas = FigureCanvasTkAgg(fig, master=win)
        canvas.get_tk_widget().pack(fill='both', expand=True)
        acc = self.metrics.get('accuracy')
        rec = self.metrics.get('recall')
        f1 = self.metrics.get('f1')
        ax.clear()
        if acc is None:
            ax.text(0.5,0.5,"No metrics yet (no corrected samples or model not trained)", ha='center', va='center', fontsize=12)
        else:
            labels = ['Accuracy','Recall','F1']
            values = [acc, rec, f1]
            bars = ax.bar(labels, values)
            ax.set_ylim(0,1)
            for rect, v in zip(bars, values):
                ax.text(rect.get_x() + rect.get_width()/2.0, v + 0.02, f"{v:.3f}", ha='center', va='bottom')
        canvas.draw()


# ============================================================================= MAIN 
def main():
    root = tk.Tk(); root.geometry("1400x700")
    root.app = ExtractorApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
