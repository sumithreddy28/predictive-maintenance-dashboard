# 🚀 QUICK START GUIDE

## **Your Predictive Maintenance System is LIVE!**

---

## 📋 How to Run (Two Terminals Required)

### **Terminal 1: Start the Backend API**
```bash
cd c:\Users\sumit\CLG STUFF\PROJECTS\Pred_main\predictive-maintenance
python backend/app.py
```
✅ Wait for: `Running on http://127.0.0.1:5000`

### **Terminal 2: Start the Frontend Server**
```bash
cd c:\Users\sumit\CLG STUFF\PROJECTS\Pred_main\predictive-maintenance\frontend
python -m http.server 8000
```
✅ You'll see: `Serving HTTP on 0.0.0.0 port 8000`

### **Step 3: Open in Browser**
```
http://localhost:8000
```

---

## 📤 How to Use

1. **Go to "CSV Upload" tab** (first tab)
2. **Drag & drop** `sample_data.csv` OR click to browse
3. **Click "🚀 Process File"**
4. **Watch predictions** appear in real-time ✅
5. **Download results** as CSV

---

## 📊 Expected Results

| Engine | Cycle | Predicted RUL | Status |
|--------|-------|---------------|--------|
| 1 | 100 | ~250-350 | 🟢 OK |
| 2 | 150 | ~200-300 | 🟢 OK |
| 3 | 200 | ~150-250 | 🟢 OK |
| 4 | 250 | ~100-200 | 🟢 OK |
| 5 | 280 | ~50-150 | 🟢 OK |

✅ All should show **green** (RUL > 100)

---

## 📁 CSV Format

**Required columns (25 total):**
```
engine_id,cycle,s1,s2,...,s20,setting1,setting2,setting3
```

**Example:**
```csv
1,100,518.67,641.82,1589.7,...,42.34,-0.0007,-0.0004,100
```

---

## 🎯 Status Colors

| Color | Status | RUL Range | Meaning |
|-------|--------|-----------|---------|
| 🟢 Green | OK | ≥ 100 | Normal operation |
| 🔵 Blue | INFO | 50-100 | Monitor |
| 🟠 Orange | WARNING | 20-50 | Plan maintenance |
| 🔴 Red | CRITICAL | < 20 | Urgent action |

---

## 📱 Features

✅ **Drag & Drop** - Easy file upload  
✅ **Real-time Progress** - See predictions as they process  
✅ **Status Colors** - Quick visual feedback  
✅ **Download Results** - Export as CSV  
✅ **Model Info** - View algorithm details  
✅ **Responsive** - Works on mobile  

---

## 🔧 API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/health` | GET | Server status |
| `/model/info` | GET | Model details |
| `/predict/rul` | POST | Get RUL prediction |

**Example Request:**
```bash
curl -X POST http://localhost:5000/predict/rul \
  -H "Content-Type: application/json" \
  -d '{
    "engine_id": 1,
    "cycle": 100,
    "sensors": {
      "s1": 518.67,
      "s2": 641.82,
      ...
    }
  }'
```

---

## 🚨 Troubleshooting

**Problem:** `Connection refused on 5000`
- **Solution:** Make sure `python backend/app.py` is running in Terminal 1

**Problem:** `Connection refused on 8000`
- **Solution:** Make sure `python -m http.server 8000` is running in Terminal 2

**Problem:** Browser shows "Failed to load resource"
- **Solution:** Hard refresh (Ctrl+Shift+R) and wait for backend to fully start

**Problem:** Predictions show ERROR
- **Solution:** Check CSV format has all 25 columns

---

## 📚 Project Structure

```
predictive-maintenance/
├── backend/
│   ├── app.py              (Flask API - 112 lines)
│   └── requirements.txt     (Dependencies)
├── frontend/
│   ├── index.html          (Dashboard)
│   ├── js/script.js        (Logic)
│   └── css/style.css       (Styling)
├── models/
│   ├── rul_model.pkl       (Trained ML model)
│   └── metadata.json       (Model info)
└── sample_data.csv         (Test data)
```

---

## 🎓 Technical Stack

- **Backend:** Flask (Python)
- **ML Model:** RandomForest (23 features)
- **Frontend:** HTML5/CSS3/Vanilla JavaScript
- **Data Format:** CSV
- **API:** REST with JSON

---

## ✨ What's Working

✅ CSV upload with validation  
✅ Batch predictions (1000s of rows)  
✅ Real-time progress tracking  
✅ Status color coding  
✅ Results export to CSV  
✅ Model information display  
✅ Responsive design  
✅ Error handling  
✅ CORS enabled  

---

## 🎯 Next Steps

1. ✅ Start both servers (backend + frontend)
2. ✅ Open http://localhost:8000 in browser
3. ✅ Upload sample_data.csv
4. ✅ Watch predictions appear
5. ✅ Download results
6. ✅ Create your own CSV and test!

---

## 💡 Tips

- Use **Ctrl+Shift+R** to hard refresh browser (clears cache)
- Check browser **DevTools Console** (F12) for errors
- Model works best with **normalized sensor values**
- Batch processing with 100ms delay between predictions

---

## 📞 Support

**Check these if something breaks:**
1. Both servers running? (5000 + 8000)
2. CSV has 25 columns?
3. All sensor values are numeric?
4. Port 5000/8000 not already in use?

---

**Status:** ✅ **PRODUCTION READY**

Enjoy your predictive maintenance system! 🚀
