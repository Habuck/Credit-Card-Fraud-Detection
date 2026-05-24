import os, json, datetime, functools, sqlite3, random
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import bcrypt, jwt, joblib, numpy as np

D  = os.path.dirname(os.path.abspath(__file__))
DB = os.path.join(D, "fraud_detection.db")
ST = os.path.join(D, "static")
SK = os.environ.get("SECRET_KEY", "fraud-detection-secret-key")

app = Flask(__name__, static_folder=ST, static_url_path="/static")
CORS(app)

# ── Load models ────────────────────────────────────────────────────────────────
ml_rf  = joblib.load(os.path.join(D, "fraud_model.pkl"))   # Random Forest

_knn_path  = os.path.join(D, "knn_model.pkl")
_meta_path = os.path.join(D, "knn_meta.json")
ml_knn     = joblib.load(_knn_path) if os.path.exists(_knn_path) else None
knn_meta   = json.load(open(_meta_path, encoding="utf-8")) if os.path.exists(_meta_path) else {}

if ml_knn:
    print(f"[+] KNN model loaded  (k={knn_meta.get('best_k','?')}, "
          f"AUC={knn_meta.get('test_roc_auc','?')})")
else:
    print("[!] KNN model NOT found – run train_knn.py first")

# ── DB helpers ─────────────────────────────────────────────────────────────────
def db():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row; return c

def init():
    d = db()
    d.executescript("""
      CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT DEFAULT 'analyst',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
      );
      CREATE TABLE IF NOT EXISTS transactions(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        features TEXT NOT NULL,
        prediction INTEGER NOT NULL,
        probability REAL NOT NULL,
        is_fraud INTEGER NOT NULL,
        amount REAL DEFAULT 0,
        model_used TEXT DEFAULT 'random_forest',
        knn_prediction INTEGER,
        knn_probability REAL,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(user_id) REFERENCES users(id)
      );
      CREATE TABLE IF NOT EXISTS alerts(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        transaction_id INTEGER,
        alert_type TEXT NOT NULL,
        message TEXT,
        is_resolved INTEGER DEFAULT 0,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(transaction_id) REFERENCES transactions(id)
      );
      CREATE TABLE IF NOT EXISTS transfers(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER,
        recipient_name TEXT NOT NULL,
        recipient_account TEXT NOT NULL,
        amount REAL NOT NULL,
        currency TEXT DEFAULT 'VND',
        note TEXT,
        status TEXT DEFAULT 'completed',
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY(user_id) REFERENCES users(id)
      );
    """)
    if not d.execute("SELECT 1 FROM users WHERE username='admin'").fetchone():
        d.execute("INSERT INTO users(username,password_hash,role)VALUES(?,?,?)",
                  ("admin", bcrypt.hashpw(b"1234", bcrypt.gensalt()).decode(), "admin"))
        print("[+] admin/1234 created")
    d.commit(); d.close()

# ── Auth helpers ───────────────────────────────────────────────────────────────
hp = lambda pw: bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()
cp = lambda pw, h: bcrypt.checkpw(pw.encode(), h.encode())
mt = lambda uid, u, r: jwt.encode(
    {"user_id": uid, "username": u, "role": r,
     "exp": datetime.datetime.utcnow() + datetime.timedelta(hours=24)},
    SK, algorithm="HS256")

def auth(f):
    @functools.wraps(f)
    def w(*a, **k):
        t = request.headers.get("Authorization", "").replace("Bearer ", "")
        if not t: return jsonify({"error": "Token missing"}), 401
        try:    request.user = jwt.decode(t, SK, algorithms=["HS256"])
        except jwt.ExpiredSignatureError: return jsonify({"error": "Token expired"}), 401
        except jwt.InvalidTokenError:    return jsonify({"error": "Invalid token"}), 401
        return f(*a, **k)
    return w

# ── Core prediction logic ──────────────────────────────────────────────────────
def _run_model(model, feats):
    """Return (prediction, probability) for any sklearn pipeline/estimator."""
    arr  = np.array(feats, dtype=float).reshape(1, -1)
    pred = int(model.predict(arr)[0])
    prob = float(model.predict_proba(arr)[0][1])
    return pred, prob

def _predict(feats, uid, amt=None, model_name="random_forest"):
    """
    Run RF prediction (always). If model_name=='knn' and KNN available,
    use KNN as the primary classification. Store both results.
    """
    amt = amt or round(random.uniform(50_000, 500_000_000))

    rf_pred, rf_prob = _run_model(ml_rf, feats)

    knn_pred = knn_prob = None
    if ml_knn:
        knn_pred, knn_prob = _run_model(ml_knn, feats)

    # Decide primary result
    if model_name == "ensemble" and ml_knn:
        primary_prob = (rf_prob + knn_prob) / 2.0
        primary_pred = 1 if primary_prob > 0.5 else 0
    elif model_name == "knn" and ml_knn:
        primary_pred, primary_prob = knn_pred, knn_prob
    else:
        primary_pred, primary_prob = rf_pred, rf_prob
        model_name = "random_forest"

    # RULE-BASED ENGINE: Override AI for suspicious amounts (>= 500,000,000 VND)
    if amt >= 500_000_000:
        primary_pred = 1
        primary_prob = 0.999
        model_name = f"{model_name} + RULE"

    fraud = primary_pred == 1
    d     = db()
    cur   = d.execute(
        """INSERT INTO transactions
           (user_id,features,prediction,probability,is_fraud,amount,
            model_used,knn_prediction,knn_probability)
           VALUES(?,?,?,?,?,?,?,?,?)""",
        (uid, json.dumps(feats), primary_pred, primary_prob,
         int(fraud), amt, model_name, knn_pred, knn_prob)
    )
    tid = cur.lastrowid
    if fraud:
        d.execute(
            "INSERT INTO alerts(transaction_id,alert_type,message)VALUES(?,?,?)",
            (tid, "FRAUD_DETECTED", f"Fraud prob {primary_prob:.2f} – {amt:,.0f} VND [{model_name}]")
        )
    d.commit(); d.close()

    result = {
        "transaction_id": tid,
        "prediction":     primary_pred,
        "probability":    primary_prob,
        "is_fraud":       fraud,
        "amount":         amt,
        "model_used":     model_name,
        "rf_prediction":  rf_pred,
        "rf_probability": rf_prob,
    }
    if ml_knn:
        result["knn_prediction"]  = knn_pred
        result["knn_probability"] = knn_prob
        result["agreement"]       = (rf_pred == knn_pred)
    return result

# ── Auth routes ────────────────────────────────────────────────────────────────
@app.route("/api/auth/register", methods=["POST"])
def register():
    j = request.get_json()
    u, p, r = j.get("username","").strip(), j.get("password",""), j.get("role","analyst")
    if not u or not p: return jsonify({"error": "Username and password required"}), 400
    if len(p) < 4:     return jsonify({"error": "Password min 4 chars"}), 400
    d = db()
    if d.execute("SELECT 1 FROM users WHERE username=?", (u,)).fetchone():
        d.close(); return jsonify({"error": "Username exists"}), 409
    cur = d.execute("INSERT INTO users(username,password_hash,role)VALUES(?,?,?)", (u, hp(p), r))
    d.commit(); uid = cur.lastrowid; d.close()
    return jsonify({"token": mt(uid, u, r), "user": {"id": uid, "username": u, "role": r}}), 201

@app.route("/api/auth/login", methods=["POST"])
def login():
    j = request.get_json()
    u, p = j.get("username","").strip(), j.get("password","")
    if not u or not p: return jsonify({"error": "Username and password required"}), 400
    d = db(); row = d.execute("SELECT * FROM users WHERE username=?", (u,)).fetchone(); d.close()
    if not row or not cp(p, row["password_hash"]):
        return jsonify({"error": "Invalid credentials"}), 401
    return jsonify({"token": mt(row["id"], row["username"], row["role"]),
                    "user": {"id": row["id"], "username": row["username"], "role": row["role"]}})

# ── Prediction routes ──────────────────────────────────────────────────────────
@app.route("/api/predict", methods=["POST"])
@auth
def predict():
    body  = request.get_json()
    feats = body.get("features", [])
    model = body.get("model", "random_forest")   # 'random_forest' | 'knn'
    if len(feats) != 30: return jsonify({"error": "Need 30 features"}), 400
    try:
        return jsonify(_predict(feats, request.user["user_id"], body.get("amount"), model))
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/api/predict/batch", methods=["POST"])
@auth
def predict_batch():
    body  = request.get_json()
    txns  = body.get("transactions", [])
    model = body.get("model", "random_forest")
    if not txns: return jsonify({"error": "No transactions"}), 400
    res = []
    for t in txns:
        f = t.get("features", [])
        if len(f) != 30: res.append({"error": "Invalid feature count"}); continue
        res.append(_predict(f, request.user["user_id"], t.get("amount"), model))
    return jsonify({"results": res})

@app.route("/api/predict/knn", methods=["POST"])
@auth
def predict_knn():
    """Shortcut – always uses KNN model."""
    if not ml_knn:
        return jsonify({"error": "KNN model not loaded. Run train_knn.py first."}), 503
    body  = request.get_json()
    feats = body.get("features", [])
    if len(feats) != 30: return jsonify({"error": "Need 30 features"}), 400
    try:
        return jsonify(_predict(feats, request.user["user_id"], body.get("amount"), "knn"))
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/api/compare", methods=["POST"])
@auth
def compare():
    """
    Run both RF and KNN on the same features and return a side-by-side comparison.
    Does NOT write to DB.
    """
    body  = request.get_json()
    feats = body.get("features", [])
    if len(feats) != 30: return jsonify({"error": "Need 30 features"}), 400
    try:
        arr         = np.array(feats, dtype=float).reshape(1, -1)
        rf_pred, rf_prob = _run_model(ml_rf, arr.flatten().tolist())
        out = {
            "random_forest": {
                "prediction":  rf_pred,
                "probability": round(rf_prob, 6),
                "is_fraud":    rf_pred == 1,
                "label":       "FRAUD" if rf_pred == 1 else "SAFE",
            }
        }
        if ml_knn:
            knn_pred, knn_prob = _run_model(ml_knn, arr.flatten().tolist())
            out["knn"] = {
                "prediction":  knn_pred,
                "probability": round(knn_prob, 6),
                "is_fraud":    knn_pred == 1,
                "label":       "FRAUD" if knn_pred == 1 else "SAFE",
                "k":           knn_meta.get("best_k"),
            }
            out["agreement"] = (rf_pred == knn_pred)
            out["consensus"]  = "FRAUD" if (rf_pred == 1 and knn_pred == 1) else \
                                "SAFE"  if (rf_pred == 0 and knn_pred == 0) else \
                                "CONFLICT"
        return jsonify(out)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

@app.route("/api/transfer", methods=["POST"])
@auth
def create_transfer():
    body = request.get_json() or {}
    recipient_name = str(body.get("recipient_name", "")).strip()
    recipient_account = str(body.get("recipient_account", "")).strip()
    amount = body.get("amount")
    note = str(body.get("note", "")).strip()

    if not recipient_name or not recipient_account:
        return jsonify({"error": "Recipient name and account are required"}), 400
    try:
        amount = float(amount)
    except (TypeError, ValueError):
        return jsonify({"error": "Amount must be a valid number"}), 400
    if amount <= 0:
        return jsonify({"error": "Amount must be greater than zero"}), 400

    d = db()
    cur = d.execute(
        """INSERT INTO transfers
           (user_id,recipient_name,recipient_account,amount,note,status)
           VALUES(?,?,?,?,?,?)""",
        (request.user["user_id"], recipient_name, recipient_account, amount, note, "completed")
    )
    d.commit()
    transfer_id = cur.lastrowid
    d.close()

    return jsonify({
        "transfer_id": transfer_id,
        "recipient_name": recipient_name,
        "recipient_account": recipient_account,
        "amount": amount,
        "note": note,
        "status": "completed",
    }), 201

@app.route("/api/transfers", methods=["GET"])
@auth
def get_transfers():
    d = db()
    rows = d.execute(
        "SELECT id,recipient_name,recipient_account,amount,note,status,created_at "
        "FROM transfers WHERE user_id=? ORDER BY created_at DESC LIMIT 20",
        (request.user["user_id"],)
    ).fetchall()
    d.close()
    return jsonify({
        "transfers": [{
            "id": r["id"],
            "recipient_name": r["recipient_name"],
            "recipient_account": r["recipient_account"],
            "amount": r["amount"],
            "note": r["note"],
            "status": r["status"],
            "created_at": r["created_at"],
        } for r in rows]
    })

# ── Query routes ───────────────────────────────────────────────────────────────
@app.route("/api/transactions", methods=["GET"])
@auth
def transactions():
    pg, pp = request.args.get("page", 1, type=int), request.args.get("per_page", 20, type=int)
    fo     = request.args.get("fraud_only", "false").lower() == "true"
    d      = db(); uid = request.user["user_id"]
    w      = "WHERE user_id=?" + (" AND is_fraud=1" if fo else "")
    total  = d.execute(f"SELECT COUNT(*) as c FROM transactions {w}", (uid,)).fetchone()["c"]
    rows   = d.execute(
        f"SELECT * FROM transactions {w} ORDER BY created_at DESC LIMIT ? OFFSET ?",
        (uid, pp, (pg - 1) * pp)
    ).fetchall()
    d.close()
    return jsonify({
        "transactions": [{
            "id":              r["id"],
            "probability":     r["probability"],
            "is_fraud":        bool(r["is_fraud"]),
            "amount":          r["amount"],
            "model_used":      r["model_used"],
            "knn_prediction":  r["knn_prediction"],
            "knn_probability": r["knn_probability"],
            "created_at":      r["created_at"],
            "features":        json.loads(r["features"]) if r["features"] else [],
        } for r in rows],
        "total": total, "page": pg, "per_page": pp,
        "total_pages": (total + pp - 1) // pp,
    })

@app.route("/api/stats", methods=["GET"])
@auth
def stats():
    d = db()
    t = d.execute("SELECT COUNT(*) as c FROM transactions").fetchone()["c"]
    f = d.execute("SELECT COUNT(*) as c FROM transactions WHERE is_fraud=1").fetchone()["c"]
    r = d.execute(
        "SELECT COUNT(*) as c FROM transactions WHERE is_fraud=1 "
        "AND created_at>=datetime('now','-24 hours')"
    ).fetchone()["c"]
    # KNN-specific stats
    knn_total  = d.execute("SELECT COUNT(*) as c FROM transactions WHERE model_used='knn'").fetchone()["c"]
    knn_fraud  = d.execute("SELECT COUNT(*) as c FROM transactions WHERE model_used='knn' AND is_fraud=1").fetchone()["c"]
    # Agreement between models (where both values exist)
    agree_row = d.execute(
        "SELECT COUNT(*) as c FROM transactions "
        "WHERE knn_prediction IS NOT NULL AND prediction=knn_prediction"
    ).fetchone()["c"]
    both_row = d.execute(
        "SELECT COUNT(*) as c FROM transactions WHERE knn_prediction IS NOT NULL"
    ).fetchone()["c"]
    d.close()
    return jsonify({
        "total_transactions": t,
        "fraud_count":        f,
        "safe_count":         t - f,
        "fraud_rate":         round(f / t * 100, 2) if t else 0.0,
        "recent_fraud_24h":   r,
        "knn_total":          knn_total,
        "knn_fraud":          knn_fraud,
        "model_agreement":    round(agree_row / both_row * 100, 2) if both_row else None,
        "knn_available":      ml_knn is not None,
        "knn_meta":           knn_meta,
    })

@app.route("/api/alerts", methods=["GET"])
@auth
def alerts():
    d    = db()
    rows = d.execute(
        "SELECT a.*,t.probability FROM alerts a "
        "JOIN transactions t ON a.transaction_id=t.id "
        "WHERE t.user_id=? ORDER BY a.created_at DESC LIMIT 50",
        (request.user["user_id"],)
    ).fetchall()
    d.close()
    return jsonify({"alerts": [{
        "id": r["id"], "transaction_id": r["transaction_id"],
        "alert_type": r["alert_type"], "message": r["message"],
        "is_resolved": bool(r["is_resolved"]), "created_at": r["created_at"],
    } for r in rows]})

@app.route("/api/alerts/<int:aid>/resolve", methods=["PUT"])
@auth
def resolve(aid):
    d = db(); d.execute("UPDATE alerts SET is_resolved=1 WHERE id=?", (aid,)); d.commit(); d.close()
    return jsonify({"message": "Resolved"})

@app.route("/api/models", methods=["GET"])
def model_info():
    """Public endpoint – model metadata (no auth required)."""
    return jsonify({
        "random_forest": {"available": True, "name": "Random Forest", "n_estimators": 100},
        "knn": {
            "available": ml_knn is not None,
            "name": "K-Nearest Neighbors",
            **knn_meta
        }
    })

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "rf_model": ml_rf is not None, "knn_model": ml_knn is not None})

# ── Static ─────────────────────────────────────────────────────────────────────
@app.route("/")
def root(): return send_from_directory(ST, "index.html")

@app.route("/<path:f>")
def static_file(f): return send_from_directory(ST, f)

# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    init()
    print("[*] http://localhost:5000 | admin/1234")
    print(f"[*] KNN available: {ml_knn is not None}")
    app.run(host="0.0.0.0", port=5000, debug=True)