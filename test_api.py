"""
test_api.py – Kiểm thử toàn bộ API endpoints
"""
import requests, json, random

BASE = "http://localhost:5000"

def sep(title):
    print(f"\n{'='*50}")
    print(f"  {title}")
    print('='*50)

# ── 1. Health ────────────────────────────────────────
sep("1. HEALTH CHECK")
r = requests.get(f"{BASE}/api/health")
print(f"Status: {r.status_code}")
print(json.dumps(r.json(), indent=2, ensure_ascii=False))

# ── 2. Models info ───────────────────────────────────
sep("2. MODEL INFO (/api/models)")
r = requests.get(f"{BASE}/api/models")
print(f"Status: {r.status_code}")
d = r.json()
print(f"  RF available  : {d['random_forest']['available']}")
print(f"  KNN available : {d['knn']['available']}")
if d["knn"]["available"]:
    print(f"  KNN best_k    : {d['knn'].get('best_k')}")
    print(f"  KNN AUC       : {d['knn'].get('test_roc_auc')}")

# ── 3. Login ─────────────────────────────────────────
sep("3. LOGIN (admin/1234)")
r = requests.post(f"{BASE}/api/auth/login",
                  json={"username": "admin", "password": "1234"})
print(f"Status: {r.status_code}")
d = r.json()
token = d.get("token", "")
print(f"Token obtained: {bool(token)}")
print(f"User: {d.get('user')}")

hdrs = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

# ── 4. Stats ─────────────────────────────────────────
sep("4. STATS (/api/stats)")
r = requests.get(f"{BASE}/api/stats", headers=hdrs)
print(f"Status: {r.status_code}")
print(json.dumps(r.json(), indent=2, ensure_ascii=False))

# ── 5. Predict RF ────────────────────────────────────
sep("5. PREDICT - Random Forest")
feats = [round(random.uniform(-5, 5), 4) for _ in range(30)]
r = requests.post(f"{BASE}/api/predict", headers=hdrs,
                  json={"features": feats, "model": "random_forest"})
print(f"Status: {r.status_code}")
res = r.json()
print(f"  prediction   : {res.get('prediction')}")
print(f"  probability  : {res.get('probability'):.4f}")
print(f"  is_fraud     : {res.get('is_fraud')}")
print(f"  model_used   : {res.get('model_used')}")
print(f"  rf_prob      : {res.get('rf_probability', 'N/A')}")
print(f"  knn_prob     : {res.get('knn_probability', 'N/A')}")
print(f"  agreement    : {res.get('agreement', 'N/A')}")

# ── 6. Predict KNN ───────────────────────────────────
sep("6. PREDICT - KNN endpoint (/api/predict/knn)")
r = requests.post(f"{BASE}/api/predict/knn", headers=hdrs,
                  json={"features": feats})
print(f"Status: {r.status_code}")
if r.status_code == 503:
    print(f"  [Expected] KNN not ready: {r.json().get('error')}")
    print("  => Train KNN first with: python train_knn.py")
else:
    res = r.json()
    print(f"  prediction  : {res.get('prediction')}")
    print(f"  probability : {res.get('probability'):.4f}")
    print(f"  model_used  : {res.get('model_used')}")

# ── 7. Compare ───────────────────────────────────────
sep("7. COMPARE RF vs KNN (/api/compare)")
r = requests.post(f"{BASE}/api/compare", headers=hdrs,
                  json={"features": feats})
print(f"Status: {r.status_code}")
res = r.json()
print(json.dumps(res, indent=2, ensure_ascii=False))

# ── 8. Batch predict ─────────────────────────────────
sep("8. BATCH PREDICT (10 transactions)")
txns = [{"features": [round(random.uniform(-5, 5), 4) for _ in range(30)]}
        for _ in range(10)]
r = requests.post(f"{BASE}/api/predict/batch", headers=hdrs,
                  json={"transactions": txns, "model": "random_forest"})
print(f"Status: {r.status_code}")
results = r.json().get("results", [])
fraud_count = sum(1 for x in results if x.get("is_fraud"))
print(f"  Processed: {len(results)} transactions")
print(f"  Fraud detected: {fraud_count}")
for i, res in enumerate(results):
    status = "FRAUD" if res.get("is_fraud") else "SAFE "
    prob = res.get("probability", 0)
    amt = res.get("amount", 0)
    print(f"  [{i+1:2d}] {status} | prob={prob:.4f} | {amt:>15,.0f} VND")

# ── 9. Transactions list ──────────────────────────────
sep("9. TRANSACTIONS LIST (/api/transactions)")
r = requests.get(f"{BASE}/api/transactions?per_page=5", headers=hdrs)
print(f"Status: {r.status_code}")
d = r.json()
print(f"  Total: {d['total']} | Page: {d['page']}/{d['total_pages']}")
for txn in d["transactions"][:3]:
    label = "FRAUD" if txn["is_fraud"] else "SAFE"
    print(f"  #{txn['id']} {label} | prob={txn['probability']:.4f} | model={txn.get('model_used','?')}")

# ── 10. Alerts ───────────────────────────────────────
sep("10. ALERTS (/api/alerts)")
r = requests.get(f"{BASE}/api/alerts", headers=hdrs)
print(f"Status: {r.status_code}")
alerts = r.json().get("alerts", [])
print(f"  Alert count: {len(alerts)}")
for a in alerts[:3]:
    print(f"  [{a['id']}] {a['alert_type']} | {a['message']}")

# ── 11. Error handling ───────────────────────────────
sep("11. ERROR HANDLING - Wrong feature count")
r = requests.post(f"{BASE}/api/predict", headers=hdrs,
                  json={"features": [1.0, 2.0, 3.0]})
print(f"Status: {r.status_code} (expected 400)")
print(f"Error: {r.json().get('error')}")

sep("12. ERROR HANDLING - No auth token")
r = requests.get(f"{BASE}/api/stats")
print(f"Status: {r.status_code} (expected 401)")
print(f"Error: {r.json().get('error')}")

print("\n" + "="*50)
print("  ALL TESTS COMPLETED")
print("="*50)
