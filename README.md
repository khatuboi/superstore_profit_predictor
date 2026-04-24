# 🛒 Superstore Profit Predictor

A machine learning project that predicts the **profit of a sales order** using the Global Superstore dataset.

## 📁 Project Structure

```
superstore-profit-predictor/
├── data/
│   └── superstore.csv           ← dataset
├── models/
│   └── profit_predictor.pkl     ← saved trained model
├── notebooks/
│   └── superstore_profit_predictor.ipynb  ← full Colab notebook
├── webapp/                      ← (future: Streamlit app)
├── train_model.py               ← script to train model
├── requirements.txt             ← Python dependencies
├── .gitignore
└── README.md
```

## 🚀 How to Run

### Option 1 — Google Colab (Recommended for beginners)
1. Open `notebooks/superstore_profit_predictor.ipynb` in [Google Colab](https://colab.research.google.com)
2. Upload `data/superstore.csv` when prompted
3. Run all cells top to bottom

### Option 2 — Local Machine
```bash
git clone https://github.com/Balagangadhar-Dev/your-repo-name.git
cd your-repo-name
pip install -r requirements.txt
python train_model.py
```

## 🤖 Model Details

| Item | Details |
|------|---------|
| Algorithm | Random Forest Regressor |
| Target | Profit ($) |
| Features | Sales, Quantity, Discount, Shipping Cost, Category, Region, Segment, Ship Mode, Order Priority |
| Train/Test Split | 80% / 20% |

## 📊 Features Used

- `sales` — order sale amount
- `quantity` — number of items
- `discount` — discount applied
- `shipping_cost` — cost to ship
- `category` — product category
- `sub_category` — product sub-category
- `region` — geographic region
- `segment` — customer segment
- `ship_mode` — shipping mode
- `order_priority` — order priority level

## 🛠️ Tech Stack

- Python 3.10
- scikit-learn
- pandas, numpy
- matplotlib, seaborn
- Google Colab
