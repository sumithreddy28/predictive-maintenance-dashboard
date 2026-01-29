# Test CSV Files

This folder contains sample CSV files to test different features of the Predictive Maintenance Dashboard.

## Files

| File | Description | Expected Results |
|------|-------------|------------------|
| `1_healthy_engines.csv` | 5 engines with low cycle (10-30) | All HEALTHY (RUL > 100) |
| `2_warning_engines.csv` | 5 engines with medium cycle (200-280) | WARNING status (RUL 20-99) |
| `3_critical_engines.csv` | 5 engines with high cycle (350-450) | CRITICAL status (RUL < 20), **triggers email alerts** |
| `4_mixed_status.csv` | 6 engines with varied cycles | Mix of HEALTHY, WARNING, CRITICAL |
| `5_single_engine.csv` | 1 engine only | Quick single-engine test |
| `6_large_batch.csv` | 15 engines | Batch processing & progress bar test |

## Usage

1. Open the dashboard (`frontend/index.html`)
2. Upload any CSV file using drag & drop or file picker
3. Click "🚀 Process File"
4. View results in the table

## Note

- **Critical status** (RUL < 20) triggers automatic email alerts
- Check the **Alerts History** tab to see logged alerts
- Use **Download CSV** to export prediction results
