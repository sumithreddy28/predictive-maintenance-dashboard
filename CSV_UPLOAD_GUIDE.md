# 📁 CSV Upload Guide - Predictive Maintenance System

## Overview

The Predictive Maintenance System now supports **CSV file uploads** for batch predictions. Upload a CSV file with sensor data and get RUL predictions for all equipment in the file.

## CSV File Format

Your CSV must have the following columns:

```
engine_id, cycle, s1, s2, s3, ..., s20, setting1, setting2, setting3
```

### Required Columns

| Column | Type | Description | Example |
|--------|------|-------------|---------|
| `engine_id` | Integer | Equipment identifier | 1, 2, 3... |
| `cycle` | Integer | Operating cycle number | 100, 150, 200... |
| `s1` to `s20` | Float | Sensor readings | 518.67, 641.82... |
| `setting1` | Float | Operational setting 1 | -0.0007 |
| `setting2` | Float | Operational setting 2 | -0.0004 |
| `setting3` | Float | Operational setting 3 | 100 |

### Total Columns: 25
- 2 ID columns (engine_id, cycle)
- 20 sensor columns (s1-s20)
- 3 setting columns (setting1-3)

## Sample CSV File

```csv
engine_id,cycle,s1,s2,s3,s4,s5,s6,s7,s8,s9,s10,s11,s12,s13,s14,s15,s16,s17,s18,s19,s20,setting1,setting2,setting3
1,100,518.67,641.82,1589.7,1408.9,14.62,21.61,553.9,2388.1,9046.2,1.3,47.3,521.72,2387.9,8138.6,0.03,0.4,239.4,2329.9,9.23,42.34,-0.0007,-0.0004,100
2,150,620.5,702.3,1650.2,1480.1,15.3,22.8,560.1,2420.5,9200.1,1.5,48.2,530.1,2400.2,8200.5,0.05,0.5,245.2,2350.1,9.5,43.2,-0.0007,-0.0004,100
3,200,680.2,750.1,1720.5,1550.3,16.1,24.2,575.3,2480.2,9350.5,1.7,49.8,545.3,2450.1,8350.2,0.08,0.6,255.1,2400.2,10.1,44.5,-0.0007,-0.0004,100
```

**Sample file included:** `sample_data.csv` in the project root

## How to Upload

### Step 1: Start the System
```bash
python backend/app.py
# Server running on http://127.0.0.1:5000
```

### Step 2: Open Dashboard
```bash
# Open frontend/index.html in browser
```

### Step 3: Upload CSV

1. Click **"CSV Upload"** tab (first tab)
2. Either:
   - Drag & drop CSV file onto the upload area, OR
   - Click "Select CSV File" button and choose file
3. Click **"Process File"** button
4. Wait for processing to complete

### Step 4: View Results

- Results displayed in table with:
  - Engine ID
  - Cycle
  - **Predicted RUL** (Remaining Useful Life in cycles)
  - **Status** (CRITICAL/WARNING/INFO/OK)
  - Error message (if any)

### Step 5: Download Results

- Click **"Download Results"** button
- Saves CSV file with predictions: `predictions_YYYY-MM-DD.csv`

## CSV Requirements

### Column Names (case-insensitive)
```
engine_id  or  id
cycle
s1 through s20
setting1, setting2, setting3
```

### Data Types
- **engine_id:** Integer (≥ 1)
- **cycle:** Integer (≥ 1)
- **Sensors (s1-s20):** Decimal numbers
- **Settings:** Decimal numbers

### Validation
- ✅ Minimum 2 rows (1 header + 1 data)
- ✅ All sensor columns required
- ✅ engine_id and cycle must be positive
- ✅ Missing values default to 0 (except settings)

## Example Workflow

### Input CSV (`equipment_data.csv`)
```csv
engine_id,cycle,s1,s2,s3,s4,s5,s6,s7,s8,s9,s10,s11,s12,s13,s14,s15,s16,s17,s18,s19,s20,setting1,setting2,setting3
1,100,518.67,641.82,1589.7,1408.9,14.62,21.61,553.9,2388.1,9046.2,1.3,47.3,521.72,2387.9,8138.6,0.03,0.4,239.4,2329.9,9.23,42.34,-0.0007,-0.0004,100
2,150,620.5,702.3,1650.2,1480.1,15.3,22.8,560.1,2420.5,9200.1,1.5,48.2,530.1,2400.2,8200.5,0.05,0.5,245.2,2350.1,9.5,43.2,-0.0007,-0.0004,100
```

### Upload Process
1. Open "CSV Upload" tab
2. Drag `equipment_data.csv` onto upload area
3. Click "Process File"
4. System makes 2 predictions

### Output
```
Engine ID | Cycle | Predicted RUL | Status
1         | 100   | 95.42         | OK
2         | 150   | 78.56         | WARNING
```

### Download Results
Results saved as: `predictions_2026-01-27.csv`

## Status Interpretation

| Predicted RUL | Status | Recommendation |
|---------------|--------|-----------------|
| < 20 cycles | 🔴 CRITICAL | **Immediate maintenance required** |
| 20-50 cycles | 🟠 WARNING | Schedule maintenance soon |
| 50-100 cycles | 🔵 INFO | Monitor equipment closely |
| > 100 cycles | 🟢 OK | Normal operation |

## Troubleshooting

### "Invalid CSV format"
- Ensure file is saved as `.csv` (not `.xlsx` or `.txt`)
- Check column names match template
- Verify all rows have 25 columns

### "No valid data found"
- Check for missing engine_id or cycle values
- Ensure engine_id and cycle are numbers > 0
- Verify header row exists

### "Server not responding"
- Ensure `python backend/app.py` is running
- Check server is on `http://127.0.0.1:5000`
- Verify no port conflicts

### Processing is very slow
- System processes one prediction at a time
- 100 rows ≈ 10-15 seconds
- This is normal

### Results showing ERROR
- Check sensor data is within reasonable ranges
- Verify settings columns have correct values
- Check for special characters or invalid numbers

## Advanced Usage

### Batch Processing
- Can upload files with 10, 50, 100+ rows
- Processing time = ~100ms per prediction
- 100 rows ≈ 10 seconds

### Large Files
- Recommended: < 500 rows per file
- For larger batches: Split into multiple CSV files

### Data Preparation (Excel)
1. Open Excel spreadsheet
2. Ensure data matches column format
3. Export as CSV:
   - File → Save As
   - Format: CSV (Comma-delimited)
   - Save file

### Data Preparation (Python)
```python
import pandas as pd

# Load data
df = pd.read_csv('your_data.csv')

# Ensure correct columns
required = ['engine_id', 'cycle', 's1', 's2', ..., 's20', 'setting1', 'setting2', 'setting3']
df = df[required]

# Save as CSV
df.to_csv('formatted_data.csv', index=False)
```

## Best Practices

✅ **DO:**
- Use consistent sensor value ranges (typically 0-10000)
- Include all 25 columns
- Use meaningful engine IDs
- Test with sample data first

❌ **DON'T:**
- Leave blank cells (use 0 instead)
- Include extra columns
- Use commas in text values
- Mix data units (ensure consistent units)

## Features

- ✅ Drag & drop upload
- ✅ Real-time progress bar
- ✅ Results table with status badges
- ✅ Download results as CSV
- ✅ Error reporting per row
- ✅ Automatic data validation

## Sample Data

A sample CSV file (`sample_data.csv`) is included in the project root with 5 equipment units.

Use this to test the upload feature:
1. Download `sample_data.csv`
2. Upload to dashboard
3. See results in real-time

## Next Steps

1. **Prepare your CSV** - Follow the format above
2. **Upload file** - Use the CSV Upload tab
3. **Review results** - Check status and RUL values
4. **Plan maintenance** - Use status to schedule maintenance
5. **Download results** - Save predictions for records

---

**Questions?** Check the main README.md or QUICKSTART.md for more help.
